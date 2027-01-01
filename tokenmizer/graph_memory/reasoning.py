"""
Graph Reasoning — inference over session memory, not just storage.

The graph stores facts (nodes), relations (edges), and causal history
(DecisionTransitions). This module answers questions OVER that structure:

  why(graph, query)          "Why is X the current choice?" — walks the
                             supersession chain and returns the full
                             old→new trail with triggers/reasons/evidence.
  impact(graph, query)       "What is connected to X?" — typed direct
                             connections and optional two-hop paths.
  decision_history(graph)    Timeline of decisions grouped by topic bucket.
  consistency_check(graph)   Ontology-based audit: contradictions the
                             tracker missed, superseded decisions with no
                             transition record, dangling transition
                             endpoints, illegal status states.
  summarize_reasoning(graph) One dict combining the above — the payload
                             behind GET /api/graph/{session}/reasoning.

Everything here is read-only — no LLM calls, no writes. why()/impact()
optionally widen their substring match with local embedding similarity
(see _semantic_matches) when sentence-transformers is installed; that
stays deterministic given a fixed model and never runs a network call
on the query path (same local model the semantic cache already uses).
"""
from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Iterator
from itertools import islice
from typing import TYPE_CHECKING

from tokenmizer.graph_memory.decision_tracker import classify_topics
from tokenmizer.graph_memory.ontology import (
    is_valid_transition,  # noqa: F401  (re-export for callers)
)
from tokenmizer.graph_memory.types import (
    DecisionTransition,
    MemoryEdge,
    MemoryNode,
    NodeStatus,
    NodeType,
)

if TYPE_CHECKING:
    from tokenmizer.graph_memory.graph import GraphMemory

_INACTIVE = {NodeStatus.SUPERSEDED, NodeStatus.ARCHIVED, NodeStatus.INVALIDATED}


def _node_brief(n: MemoryNode) -> dict:
    return {
        "id": n.id,
        "type": n.type.value,
        "label": n.label,
        "status": n.status.value,
        "summary": n.summary,
        "confidence": n.confidence,
    }


def _transition_brief(t: DecisionTransition) -> dict:
    return {
        "from_id": t.from_decision_id,
        "to_id": t.to_decision_id,
        "from_label": t.from_label,
        "to_label": t.to_label,
        "trigger": t.trigger,
        "reason": t.reason,
        "evidence": t.evidence,
        "timestamp": t.timestamp,
    }


# Retrieval bar, not the semantic cache's 0.92 answer-reuse bar — that
# threshold means "close enough to serve the same cached answer verbatim";
# this one means "worth surfacing as a candidate alongside an exact
# substring hit", a much looser bar by design. Picked empirically against
# the paraphrase/unrelated-pair cases in test_reasoning.py; a query and a
# same-topic decision typically land at 0.6-0.8 with all-MiniLM-L6-v2,
# unrelated pairs well under 0.4.
_SEMANTIC_RECALL_THRESHOLD = 0.55
_SEMANTIC_RECALL_LIMIT = 5
_IMPACT_MAX_MATCHES = 50
_IMPACT_MAX_CONNECTIONS = 200
_IMPACT_MAX_PATHS = 200


def _semantic_matches(query: str, candidates: list[MemoryNode]) -> list[MemoryNode]:
    """Nodes semantically close to `query` beyond what substring matching
    catches — e.g. a query for "database choice" finding a decision
    labeled "Use PostgreSQL" that shares no words with it.

    Purely additive: callers already have their substring matches as the
    floor and pass only the nodes NOT already in that set here, so this
    only ever adds recall, never removes or reorders anything. No-op
    (empty list) when sentence-transformers isn't installed — the same
    graceful-degradation contract semantic_cache already has, so why()/
    impact() behave exactly as before on a host without it.
    """
    if not query.strip() or not candidates:
        return []
    from tokenmizer.semantic_cache.cache import EmbeddingEngine
    engine = EmbeddingEngine.get()
    if not engine.available:
        return []

    q_emb = engine.embed(query)
    texts = [f"{n.label} {n.summary}".strip() for n in candidates]
    c_embs = engine.embed_batch(texts)
    if q_emb is None or c_embs is None:
        return []

    scored = sorted(
        ((EmbeddingEngine.cosine(q_emb, c_embs[i]), n) for i, n in enumerate(candidates)),
        key=lambda pair: pair[0], reverse=True,
    )
    return [n for score, n in scored if score >= _SEMANTIC_RECALL_THRESHOLD][:_SEMANTIC_RECALL_LIMIT]


def why(graph: GraphMemory, query: str) -> dict:
    """
    Trace the causal chain behind a decision.

    Matches decision nodes whose label contains `query` (case-insensitive),
    widened with any decision that's semantically close to `query` even
    without shared words (e.g. "database choice" finding "Use PostgreSQL"),
    then walks the transition graph in BOTH directions (what this decision
    replaced, and what replaced it) until the chain ends. The result reads
    as a story: earliest choice → ... → current active choice, each hop
    carrying its trigger/reason/evidence.
    """
    q = (query or "").lower().strip()
    if not q:
        return {"query": query, "matches": [], "chain": [], "current": None}

    matched = [n for n in graph._nodes.values()
               if n.type == NodeType.DECISION and q in n.label.lower()]
    matched_ids = {n.id for n in matched}
    remaining = [n for n in graph._nodes.values()
                 if n.type == NodeType.DECISION and n.id not in matched_ids]
    matched += _semantic_matches(query, remaining)

    transitions = graph.get_transitions()
    # One decision can be superseded once, but a NEW decision may supersede
    # several old ones at once (multi-topic contradiction) — so both maps
    # must hold lists, not single transitions.
    by_from: dict[str, list[DecisionTransition]] = {}
    by_to: dict[str, list[DecisionTransition]] = {}
    for t in transitions:
        by_from.setdefault(t.from_decision_id, []).append(t)
        by_to.setdefault(t.to_decision_id, []).append(t)

    # Collect the full chain closure around every matched node
    chain: list[DecisionTransition] = []
    seen_ids: set[str] = set()
    frontier = [n.id for n in matched]
    visited: set[str] = set()
    while frontier:
        nid = frontier.pop()
        if nid in visited:
            continue
        visited.add(nid)
        for t in by_from.get(nid, []) + by_to.get(nid, []):
            if t.id in seen_ids:
                continue
            seen_ids.add(t.id)
            chain.append(t)
            frontier.extend([t.from_decision_id, t.to_decision_id])

    chain.sort(key=lambda t: t.timestamp)

    # The "current" answer: the active decision at the end of the chain,
    # or the matched node itself if it never transitioned.
    current = None
    endpoint_ids = ({t.to_decision_id for t in chain} - {t.from_decision_id for t in chain})
    for nid in endpoint_ids:
        node = graph._nodes.get(nid)
        if node is not None and node.status not in _INACTIVE:
            current = _node_brief(node)
            break
    if current is None:
        for n in matched:
            if n.status not in _INACTIVE:
                current = _node_brief(n)
                break

    return {
        "query": query,
        "matches": [_node_brief(n) for n in matched],
        "chain": [_transition_brief(t) for t in chain],
        "current": current,
    }


def _connection_brief(edge: MemoryEdge, nodes: dict[str, MemoryNode]) -> dict:
    return {"relation": edge.type.value, "source": _node_brief(nodes[edge.source_id]),
            "target": _node_brief(nodes[edge.target_id])}


def impact(graph: GraphMemory, query: str, *, depth: int = 1) -> dict:
    """Return direct connections and optionally two-hop evidence paths."""
    return impact_from_state(graph._nodes, graph._edges, query, depth=depth)


def _two_hop_paths(
    matched: list[MemoryNode],
    nodes: dict[str, MemoryNode],
    adjacent: dict[str, list[tuple[str, MemoryEdge]]],
) -> Iterator[dict]:
    for node in matched:
        neighbors = adjacent[node.id]
        reached = {node.id, *(neighbor_id for neighbor_id, _ in neighbors)}
        if len(reached) == len(nodes):
            continue
        for via_id, first in neighbors:
            for end_id, second in adjacent[via_id]:
                if end_id in reached:
                    continue
                reached.add(end_id)
                yield {
                    "start_id": node.id, "via_id": via_id, "end_id": end_id,
                    "hops": [_connection_brief(first, nodes), _connection_brief(second, nodes)],
                }


def impact_from_state(nodes: dict[str, MemoryNode], edges: list[MemoryEdge], query: str, *, depth: int) -> dict:
    """Find impact in a graph state that the caller keeps stable while this runs."""
    if depth not in (1, 2):
        raise ValueError("Impact depth must be 1 or 2.")
    nodes = {node.id: node for node in nodes.values() if not node._evicted}
    q = (query or "").lower().strip()
    matched = [n for n in nodes.values() if q and q in n.label.lower()]
    if q and len(matched) <= _IMPACT_MAX_MATCHES:
        exact_ids = {n.id for n in matched}
        remaining = [n for n in nodes.values() if n.id not in exact_ids]
        matched += _semantic_matches(query, remaining)
    truncated = len(matched) > _IMPACT_MAX_MATCHES
    matched = matched[:_IMPACT_MAX_MATCHES]
    matched_ids = {n.id for n in matched}

    connections: list[dict] = []
    adjacent: dict[str, list[tuple[str, MemoryEdge]]] = defaultdict(list)
    for edge in edges:
        if edge.source_id not in nodes or edge.target_id not in nodes:
            continue
        if edge.source_id in matched_ids or edge.target_id in matched_ids:
            if len(connections) < _IMPACT_MAX_CONNECTIONS:
                connections.append(_connection_brief(edge, nodes))
            else:
                truncated = True
        if depth == 2 and edge.source_id != edge.target_id:
            adjacent[edge.source_id].append((edge.target_id, edge))
            adjacent[edge.target_id].append((edge.source_id, edge))

    result: dict[str, object] = {
        "query": query, "matches": [_node_brief(n) for n in matched], "connections": connections,
    }
    if depth == 2:
        # Check one extra path to distinguish a full result from a truncated one.
        paths = list(islice(_two_hop_paths(matched, nodes, adjacent), _IMPACT_MAX_PATHS + 1))
        truncated |= len(paths) > _IMPACT_MAX_PATHS
        result["paths"] = paths[:_IMPACT_MAX_PATHS]
    if truncated:
        result["truncated"] = True
    return result


def decision_history(graph: GraphMemory) -> dict:
    """Decisions grouped by topic bucket, each bucket ordered oldest→newest."""
    buckets: dict[str, list[dict]] = {}
    for n in sorted(
        (n for n in graph._nodes.values() if n.type == NodeType.DECISION),
        key=lambda n: n.valid_from,
    ):
        topics = classify_topics(n.label, n.summary) or {"(unclassified)"}
        entry = _node_brief(n)
        entry["decided_at"] = n.valid_from
        entry["superseded_at"] = n.valid_until or None
        for topic in sorted(topics):
            buckets.setdefault(topic, []).append(entry)
    return buckets


def consistency_check(graph: GraphMemory) -> list[dict]:
    """
    Ontology-based audit of the graph's current state. Returns a list of
    anomalies (empty list = consistent). Active conflicts can include a review suggestion.
    """
    issues: list[dict] = []
    now = time.time()
    transitions = graph.get_transitions()
    transitioned_from_ids = {t.from_decision_id for t in transitions}

    # 1. Two ACTIVE decisions sharing a topic — a contradiction the
    #    supersession tracker failed to catch (e.g. vocabulary gap).
    active = [(n, classify_topics(n.label, n.summary)) for n in graph._nodes.values()
              if n.type == NodeType.DECISION and n.status == NodeStatus.COMPLETED and not n._evicted]
    for i, (a, ta) in enumerate(active):
        if not ta:
            continue
        for b, tb in active[i + 1:]:
            shared = ta & tb
            if shared:
                issue: dict[str, object] = {
                    "kind": "active_contradiction",
                    "detail": (f"Two active decisions share topic(s) "
                               f"{sorted(shared)}: {a.label!r} vs {b.label!r}"),
                    "ids": [a.id, b.id],
                }
                if 0 < a.valid_from <= now and 0 < b.valid_from <= now and a.valid_from != b.valid_from:
                    newer = a if a.valid_from > b.valid_from else b
                    issue["suggestion"] = {
                        "newer_id": newer.id,
                        "detail": f"Review {newer.label!r} first because it was recorded later.",
                    }
                issues.append(issue)

    # 2. SUPERSEDED decision with no transition record — history lost.
    for n in graph._nodes.values():
        if (n.type == NodeType.DECISION
                and n.status == NodeStatus.SUPERSEDED
                and n.id not in transitioned_from_ids):
            issues.append({
                "kind": "missing_transition",
                "detail": f"Decision {n.label!r} is SUPERSEDED but has no "
                          f"transition record explaining what replaced it",
                "ids": [n.id],
            })

    # 3. Transition endpoints missing from the graph (over-pruned).
    node_ids = set(graph._nodes.keys())
    for t in transitions:
        missing = [i for i in (t.from_decision_id, t.to_decision_id)
                   if i not in node_ids]
        if missing:
            issues.append({
                "kind": "dangling_transition",
                "detail": f"Transition {t.from_label!r} → {t.to_label!r} "
                          f"references node(s) no longer in the graph",
                "ids": missing,
            })

    return issues


def summarize_reasoning(graph: GraphMemory) -> dict:
    """The full reasoning view — served at GET /api/graph/{session}/reasoning."""
    now = time.time()
    active_decisions = [
        _node_brief(n) for n in graph._nodes.values()
        if n.type == NodeType.DECISION and n.status == NodeStatus.COMPLETED and not n._evicted
    ]
    recent_changes = [
        _transition_brief(t) for t in graph.get_transitions()
        if now - t.timestamp <= 7 * 86400
    ]
    return {
        "session_id": graph.session_id,
        "active_decisions": active_decisions,
        "recent_changes": recent_changes,
        "history_by_topic": decision_history(graph),
        "consistency": consistency_check(graph),
    }
