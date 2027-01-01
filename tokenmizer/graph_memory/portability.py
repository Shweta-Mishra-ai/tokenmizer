from __future__ import annotations

import sqlite3
import time
import uuid
from dataclasses import fields, replace
from math import isfinite
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tokenmizer.graph_memory.persistence import edge_key, insert_new_session
from tokenmizer.graph_memory.types import DecisionTransition, MemoryEdge, MemoryNode, NodeType
from tokenmizer.security.fencing import is_injection_text
from tokenmizer.security.redaction import redact

if TYPE_CHECKING:
    from tokenmizer.graph_memory.graph import GraphMemory


_MAX_TRANSITIONS = 2_000
_MAX_SEQUENCE = 2**31 - 1


class SessionImportError(ValueError):
    """The session bundle cannot be imported safely."""


class SessionMemory(BaseModel):
    """Versioned JSON for the active graph and its decision history."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    version: Literal[1]
    nodes: list[MemoryNode] = Field(min_length=1)
    edges: list[MemoryEdge]
    transitions: list[DecisionTransition]

    @model_validator(mode="after")
    def validate_relationships(self) -> SessionMemory:
        node_ids = {node.id for node in self.nodes if not node._evicted}
        if "" in node_ids or len(node_ids) != len(self.nodes):
            raise ValueError("Nodes must have unique nonempty IDs and belong to the active graph.")
        if any(edge.source_id not in node_ids or edge.target_id not in node_ids for edge in self.edges):
            raise ValueError("Every edge must connect two nodes in the export.")
        if len({edge_key(edge) for edge in self.edges}) != len(self.edges):
            raise ValueError("Edges must be unique.")
        if len({transition.id for transition in self.transitions}) != len(self.transitions):
            raise ValueError("Decision transition IDs must be unique.")
        # Decision history can name past nodes that have already been pruned.
        return self


def _redacted_node(node: MemoryNode) -> MemoryNode:
    return replace(node, label=redact(node.label), summary=redact(node.summary))


def _redacted_transition(transition: DecisionTransition) -> DecisionTransition:
    return replace(
        transition,
        from_label=redact(transition.from_label),
        to_label=redact(transition.to_label),
        trigger=redact(transition.trigger),
        reason=redact(transition.reason),
        evidence=redact(transition.evidence),
    )


def export_session_memory(
    graph: GraphMemory, *, transitions: list[DecisionTransition] | None = None,
) -> SessionMemory | None:
    nodes = [_redacted_node(node) for node in graph._nodes.values() if not node._evicted]
    if not nodes:
        return None
    node_ids = {node.id for node in nodes}
    if transitions is None:
        transitions = graph.get_transitions()
    return SessionMemory(
        version=1,
        nodes=nodes,
        edges=[
            replace(edge) for edge in graph._edges
            if edge.source_id in node_ids and edge.target_id in node_ids
        ],
        transitions=[_redacted_transition(t) for t in transitions],
    )


def _validate_import(bundle: SessionMemory, max_nodes: int) -> None:
    # The normal pruning target is soft for active decisions. Allow room for
    # a graph above that target while capping untrusted imports.
    if len(bundle.nodes) > 2 * max_nodes:
        raise SessionImportError("Session memory exceeds the configured import node limit.")
    if len(bundle.transitions) > _MAX_TRANSITIONS:
        raise SessionImportError(f"Session memory exceeds the import transition limit of {_MAX_TRANSITIONS}.")

    for group in (bundle.nodes, bundle.edges, bundle.transitions):
        for item in group:
            for field in fields(item):
                value = getattr(item, field.name)
                if isinstance(value, str):
                    try:
                        value.encode("utf-8")
                    except UnicodeEncodeError as e:
                        raise SessionImportError("Session memory contains invalid Unicode.") from e
                elif isinstance(value, float) and not isfinite(value):
                    raise SessionImportError("Session memory contains a non-finite number.")

    now = time.time()
    node_types = {node.id: node.type for node in bundle.nodes}
    for node in bundle.nodes:
        if not all(0 <= stamp <= now for stamp in (
            node.created_at, node.updated_at, node.valid_from, node.valid_until, node.last_decayed_at,
        )):
            raise SessionImportError("Node timestamps must be nonnegative and cannot be in the future.")
        if not (0 <= node.turn <= _MAX_SEQUENCE and 0 <= node.seq <= _MAX_SEQUENCE):
            raise SessionImportError(f"Node turn and seq must be between 0 and {_MAX_SEQUENCE}.")
        if not node.label.strip() or len(node.label) > 120 or len(node.summary) > 300:
            raise SessionImportError("Node labels must have 1–120 characters and summaries at most 300.")
        if not (0 <= node.importance <= 1 and 0 <= node.confidence <= 1):
            raise SessionImportError("Node importance and confidence must be between 0 and 1.")
        if is_injection_text(node.label) or is_injection_text(node.summary):
            raise SessionImportError("Session memory contains text rejected by the memory safety check.")

    if any(not 0 <= edge.weight <= 1 for edge in bundle.edges):
        raise SessionImportError("Edge weights must be between 0 and 1.")

    for transition in bundle.transitions:
        if not 0 <= transition.timestamp <= now:
            raise SessionImportError("Transition timestamps must be nonnegative and cannot be in the future.")
        if not -1 <= transition.confidence_delta <= 1:
            raise SessionImportError("Transition confidence changes must be between -1 and 1.")
        # An absent endpoint may be a pruned decision. Present endpoints must be decisions.
        if any(node_types.get(node_id, NodeType.DECISION) != NodeType.DECISION
               for node_id in (transition.from_decision_id, transition.to_decision_id)):
            raise SessionImportError("A transition endpoint in the export must be a decision node.")
        labels = (transition.from_label, transition.to_label)
        details = (transition.trigger, transition.reason, transition.evidence)
        if any(len(text) > 120 for text in labels) or any(len(text) > 300 for text in details):
            raise SessionImportError("Transition labels can have up to 120 characters and details up to 300.")
        if any(is_injection_text(text) for text in (*labels, *details)):
            raise SessionImportError("Session memory contains text rejected by the memory safety check.")


def import_session_memory(graph: GraphMemory, bundle: SessionMemory) -> None:
    if graph._disk_version != 0 or graph._nodes or graph._edges or graph._transitions:
        raise sqlite3.OperationalError("Could not open a fresh graph for session import.")

    _validate_import(bundle, graph.max_nodes)
    ids: dict[str, str] = {}
    nodes: dict[str, MemoryNode] = {}
    for node in bundle.nodes:
        clean = _redacted_node(node)
        label = clean.label[:120]
        new_id = graph._node_id(node.type.value, graph._normalize_label(label))
        if new_id in nodes:
            raise SessionImportError("Imported nodes must have distinct normalized type and label pairs.")
        ids[node.id] = new_id
        nodes[new_id] = replace(clean, id=new_id, label=label, summary=clean.summary[:300])

    def decision_id(old_id: str, label: str) -> str:
        # Pruned decisions can appear only in the transition history.
        return ids.get(old_id) or graph._node_id(NodeType.DECISION.value, graph._normalize_label(label[:120]))

    edges = [replace(edge, source_id=ids[edge.source_id], target_id=ids[edge.target_id]) for edge in bundle.edges]
    transitions = []
    for original in bundle.transitions:
        transition = _redacted_transition(original)
        transitions.append(replace(
            transition,
            id=uuid.uuid4().hex,
            session_id=graph.session_id,
            from_decision_id=decision_id(transition.from_decision_id, transition.from_label),
            to_decision_id=decision_id(transition.to_decision_id, transition.to_label),
        ))

    graph._nodes = nodes
    graph._edges = edges
    graph._transitions = transitions
    insert_new_session(graph)
