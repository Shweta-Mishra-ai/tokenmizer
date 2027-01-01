"""
Session / graph inspection, checkpoint, and decision-management endpoints.

Extracted from app.py to keep that file focused on the core proxy path
(POST /v1/chat/completions, /health, app setup). These ~15 auxiliary
REST endpoints (graph stats/viz/history/reasoning/obsidian exports,
manual checkpoints, decision invalidation, resume) are all read/inspect
or session-admin operations layered on top of the same GraphMemory
instances the proxy path manages — none of them are on the hot request
path, so isolating them here means a change to one doesn't require
re-reading (or risking a regression in) chat_completions() and vice
versa.

Shared state (settings, singletons like _analytics/_cache/_checkpoint_mgr,
and helpers like _get_graph_async/_check_rate_limit) stays defined in
app.py and is referenced here via `app_module.<name>` rather than
imported by value — this is the same lazy-module-reference pattern the
test suite already relies on (see e.g. test_persist_retry.py patching
`app_module._analytics`), so existing monkeypatch-based tests keep
working unchanged, and a value reassigned on app_module after import
(e.g. `monkeypatch.setattr(app_module, "_GRAPH_CACHE_MAX", ...)`) is
still honored since we never bind a stale local copy of it.

Pure code motion — no behavior changes.
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from contextlib import asynccontextmanager
from copy import copy
from dataclasses import replace

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field

from tokenmizer.api import app as app_module
from tokenmizer.core.errors import CheckpointReadError
from tokenmizer.core.tokenizer import count_tokens
from tokenmizer.graph_memory.persistence import delete_session_rows, read_transitions
from tokenmizer.graph_memory.portability import (
    SessionImportError,
    SessionMemory,
    export_session_memory,
    import_session_memory,
)
from tokenmizer.security.auth import verify_api_key
from tokenmizer.security.ownership import (
    DEV_PRINCIPAL,
    OwnershipUnavailable,
    SessionAccessDenied,
)
from tokenmizer.security.redaction import redact_messages

logger = logging.getLogger(__name__)

router = APIRouter()

_CHECKPOINT_UNAVAILABLE_HEADERS = {
    app_module.CHECKPOINT_READ_STATUS_HEADER: "unavailable",
    "Cache-Control": "no-store",
}


@asynccontextmanager
async def _locked_graph(session_id: str):
    """The session's graph, with its lock held while the caller reads it.

    Extraction runs in a worker thread under this lock, mutating the node
    dict; a route iterating that dict without the lock could fail with
    "dictionary changed size during iteration" while a chat turn for the
    same session was in flight. Marked in use too, so cache eviction does
    not detach the instance mid-read.
    """
    graph = await app_module._get_graph_async(session_id)
    async with app_module._get_session_lock(session_id):
        with app_module._session_in_use(session_id):
            yield graph


async def verify_session_access(request: Request) -> None:
    """FastAPI dependency enforcing session ownership on session-scoped
    routes. Must be listed AFTER verify_api_key, which establishes
    `request.state.principal`.

    Reads session_id from the path (e.g. /api/graph/{session_id}) or the
    query string (e.g. /api/checkpoint?session_id=...), whichever the
    route uses. A route with no session_id at all is unaffected.

    Read-only routes do not claim ownership (claim=False): a GET for a
    session that was never created should fall through to its normal
    404/empty response rather than staking a claim as a side effect.
    """
    session_id = (request.path_params.get("session_id")
                  or request.query_params.get("session_id"))
    if not session_id:
        return

    principal = getattr(request.state, "principal", None)
    if principal is None:
        # verify_api_key didn't run or didn't set one — fail closed.
        raise HTTPException(
            status_code=503,
            detail="Session access could not be evaluated — request rejected.",
        )

    claim = request.method not in ("GET", "HEAD", "OPTIONS")
    try:
        app_module._ownership.check_access(session_id, principal, claim=claim)
        # An unclaimed session can still hold data — written by the MCP
        # server's offline fallback or the Memory library, neither of which
        # claims. With several tenants, "nobody owns it" must not mean
        # "anybody may read it".
        if (not claim and _multi_tenant()
                and app_module._ownership.owner_of(session_id) is None):
            raise SessionAccessDenied(session_id)
    except SessionAccessDenied:
        logger.warning(
            f"Denied {request.method} {request.url.path} — session "
            f"{session_id!r} belongs to a different principal"
        )
        # 404, not 403: confirming that a session exists but belongs to
        # someone else is itself a disclosure (it turns the endpoint into
        # a session-name oracle). Indistinguishable from "no such session".
        raise HTTPException(
            status_code=404,
            detail=f"No session '{session_id}' found.",
        ) from None
    except OwnershipUnavailable as e:
        logger.error(f"Ownership store unavailable, denying request: {e}")
        raise HTTPException(
            status_code=503,
            detail="Session ownership state unavailable — request rejected "
                   "for safety. This is a server-side problem.",
        ) from e


def _internal_error(context: str, e: Exception) -> HTTPException:
    """
    Build a 500 HTTPException for an unexpected failure without leaking
    the raw exception text to the client.

    these three handlers (checkpoint creation, decision
    invalidation, resume) must not put `detail=str(e)` in a response —
    `str(e)` on things like `sqlite3.OperationalError` or a filesystem
    error routinely embeds real disk paths, and other exception types
    can include similarly internal detail. `chat_completions()`'s own
    provider-failure handler already avoids this via a
    correlation id: full detail goes to the server log, the client gets
    a generic message plus the id to reference when asking for help.
    Factored out here since the same pattern was needed at all three
    call sites — one shared helper instead of three copies.
    """
    correlation_id = uuid.uuid4().hex[:12]
    logger.error(f"{context} [{correlation_id}]: {e}")
    return HTTPException(
        status_code=500,
        detail=f"{context} (ref: {correlation_id}). Check server logs for details.",
    )


@router.get("/api/stats", dependencies=[Depends(verify_api_key), Depends(verify_session_access), Depends(app_module._check_rate_limit)])
async def stats(request: Request, session_id: str | None = None):
    # With several API keys each key is a tenant, and the deployment-wide
    # totals are other tenants' traffic. Each sees its own sessions (and
    # its own session-less requests, recorded under its anonymous scope).
    #
    # A session_id narrows it to that session; access to it was checked by
    # verify_session_access. It used to be ignored, so `tokenmizer stats
    # <session>` printed the global totals for any id, one that never
    # existed included.
    if session_id:
        return app_module._analytics.summary(scope={session_id})
    if not _multi_tenant():
        return app_module._analytics.summary()
    principal = getattr(request.state, "principal", DEV_PRINCIPAL)
    try:
        owned = set(app_module._ownership.sessions_for(principal))
    except OwnershipUnavailable:
        raise HTTPException(status_code=503,
                            detail="Session ownership state unavailable.") from None
    owned.add(f"__anon__:{principal}")
    return app_module._analytics.summary(scope=owned)


def _multi_tenant() -> bool:
    return any(getattr(app_module.settings, "api_keys", []) or [])


class AnalyzeRequest(BaseModel):
    """File analysis request. Content is sent inline rather than as a
    path: the server may be a container or a remote host, so a path the
    CLIENT can see usually means nothing to it, and accepting one would
    be an arbitrary-file-read primitive besides."""
    filename: str
    content: str
    token_budget: int = 500
    query: str = ""


@router.post("/api/analyze", dependencies=[Depends(verify_api_key), Depends(app_module._check_rate_limit)])
async def analyze_file(req: AnalyzeRequest):
    """Summarise a large file into a token-budgeted digest.

    The same FileIntelligence used by layer 0 of the proxy pipeline and
    by the `analyze` plugin skill, exposed for callers that are not
    inside Claude Code — a shell, a script, curl, another editor. The
    README previously documented this as a known missing piece.
    """
    if req.token_budget <= 0 or req.token_budget > 100_000:
        raise HTTPException(
            status_code=422,
            detail="token_budget must be between 1 and 100000.",
        )
    if not req.filename.strip():
        raise HTTPException(status_code=422, detail="filename is required.")

    try:
        # Parsing a large CSV or PDF is CPU work measured in seconds; on the
        # event loop it stalled every other request for that long.
        result = await asyncio.to_thread(
            app_module._file_intelligence.process,
            req.content, req.filename,
            token_budget=req.token_budget, query=req.query,
        )
    except Exception as e:
        raise _internal_error("File analysis failed", e) from e

    return {
        "filename": req.filename,
        "file_type": result.file_type,
        "original_tokens": result.original_tokens,
        "extracted_tokens": result.extracted_tokens,
        "tokens_saved": result.tokens_saved,
        "savings_pct": result.savings_pct,
        "strategy_used": result.strategy_used,
        "was_truncated": result.was_truncated,
        "content": result.content,
        "summary": result.summary,
    }


@router.get("/api/cache/stats", dependencies=[Depends(verify_api_key), Depends(verify_session_access), Depends(app_module._check_rate_limit)])
async def cache_stats():
    # Preferences are NOT reported here. They used to live inside the
    # semantic cache and were never written, so this endpoint carried a
    # permanently-empty field implying a feature that did not run. They
    # are their own thing now, per principal, under /api/preferences.
    return app_module._cache.stats()


@router.get("/api/preferences", dependencies=[Depends(verify_api_key), Depends(app_module._check_rate_limit)])
async def list_preferences(request: Request):
    """What this principal's habits are remembered as, and what that costs.

    A memory of a person has to be readable by that person. `injected` is
    the exact text added to a system prompt, so "why does it keep doing
    that" has an answer you can look at rather than infer.
    """
    store = app_module._preferences
    if store is None:
        return {"enabled": False, "preferences": [], "injected": "",
                "note": "preferences.enabled is off; nothing is remembered "
                        "and nothing is injected."}
    principal = getattr(request.state, "principal", DEV_PRINCIPAL)
    settings = app_module.settings.preferences
    return {
        "enabled": True,
        "preferences": [{"key": k, "value": v}
                        for k, v in store.all(principal)],
        "injected": store.context(principal, max_items=settings.max_items,
                                  max_chars=settings.max_chars),
    }


@router.delete("/api/preferences", dependencies=[Depends(verify_api_key), Depends(app_module._check_rate_limit)])
async def forget_preferences(request: Request, key: str = ""):
    """Forget one preference, or all of them.

    A memory with no way to say "stop remembering that" is a liability.
    """
    store = app_module._preferences
    if store is None:
        return {"enabled": False, "forgotten": 0}
    principal = getattr(request.state, "principal", DEV_PRINCIPAL)
    return {"enabled": True, "forgotten": store.forget(principal, key or None)}


@router.get("/api/graph/{session_id}/history", dependencies=[Depends(verify_api_key), Depends(verify_session_access), Depends(app_module._check_rate_limit)])
async def get_graph_history(session_id: str, at_time: float = 0.0, top_k: int = 12):
    """
    Query graph state at a specific Unix timestamp.
    at_time=0.0 (default) returns current state (equivalent to /viz).
    at_time=<unix_ts> returns which nodes were active at that point in time.

    Useful for: debugging decision changes, audit trail, "what did we decide
    at 2pm?" queries.
    """
    async with _locked_graph(session_id) as graph:
        if at_time == 0.0:
            nodes = graph.query("", top_k=top_k)
        else:
            nodes = graph.query_at_time("", at_time=at_time, top_k=top_k)
        return {
            "session_id": session_id,
            "at_time": at_time or None,
            "nodes": [
                {
                    "id": n.id, "label": n.label, "type": n.type.value,
                    "status": n.status.value, "importance": n.importance,
                    "valid_from": n.valid_from, "valid_until": n.valid_until or None,
                }
                for n in nodes
            ],
            "count": len(nodes),
        }


@router.get("/api/graph/{session_id}", dependencies=[Depends(verify_api_key), Depends(verify_session_access), Depends(app_module._check_rate_limit)])
async def get_graph(session_id: str):
    async with _locked_graph(session_id) as graph:
        return graph.stats()


@router.get("/api/graph/{session_id}/viz", dependencies=[Depends(verify_api_key), Depends(verify_session_access), Depends(app_module._check_rate_limit)])
async def get_graph_viz(session_id: str):
    """
    Return full graph as D3-compatible JSON for visualization.
    {nodes: [...], edges: [...], meta: {...}}
    Used by the dashboard Graph tab and any external viz tool.
    """
    async with _locked_graph(session_id) as graph:
        return graph.to_vis_json()


@router.get("/api/graph/{session_id}/html", dependencies=[Depends(verify_api_key), Depends(verify_session_access), Depends(app_module._check_rate_limit)])
async def get_graph_html(session_id: str):
    """Shareable standalone interactive graph — open in a browser, drag/zoom,
    screenshot, share. Self-contained dark-theme D3 force layout."""
    from tokenmizer.graph_memory.visualization import to_share_html
    async with _locked_graph(session_id) as graph:
        return HTMLResponse(to_share_html(graph))


@router.get("/api/ontology", dependencies=[Depends(verify_api_key), Depends(verify_session_access), Depends(app_module._check_rate_limit)])
async def get_ontology():
    """The TokenMizer graph ontology: node/edge types with semantics and
    the status state machine. Machine-readable — what the graph CAN contain
    and which lifecycle transitions are legal."""
    from tokenmizer.graph_memory.ontology import ontology_dict
    return ontology_dict()


@router.get("/api/graph/{session_id}/why", dependencies=[Depends(verify_api_key), Depends(verify_session_access), Depends(app_module._check_rate_limit)])
async def get_graph_why(session_id: str, q: str):
    """Reasoning: trace the causal chain behind a decision. Matches decision
    nodes containing `q`, walks the supersession chain in both directions,
    and returns the old→new trail with trigger/reason/evidence per hop,
    plus the currently active choice."""
    from tokenmizer.graph_memory.reasoning import why
    async with _locked_graph(session_id) as graph:
        return why(graph, q)


@router.get("/api/graph/{session_id}/impact", dependencies=[Depends(verify_api_key), Depends(verify_session_access), Depends(app_module._check_rate_limit)])
async def get_graph_impact(session_id: str, q: str, depth: int = Query(1, ge=1, le=2)):
    """Read the links and optional two-hop paths for matching session memory."""
    from tokenmizer.graph_memory.reasoning import impact_from_state
    async with _locked_graph(session_id) as graph:
        if graph._load_failed:
            raise HTTPException(status_code=503, detail="Session memory could not be read.")
        # Read a stable copy before running embedding lookup and traversal in a worker.
        nodes = {node_id: replace(node) for node_id, node in graph._nodes.items() if not node._evicted}
        edges = [replace(edge) for edge in graph._edges
                 if edge.source_id in nodes and edge.target_id in nodes]
    return await asyncio.to_thread(impact_from_state, nodes, edges, q, depth=depth)


@router.get("/api/graph/{session_id}/reasoning", dependencies=[Depends(verify_api_key), Depends(verify_session_access), Depends(app_module._check_rate_limit)])
async def get_graph_reasoning(session_id: str):
    """Full reasoning view over session memory: active decisions, recent
    changes, decision history grouped by topic, and an ontology-based
    consistency audit (contradictions, missing/dangling transitions)."""
    from tokenmizer.graph_memory.reasoning import summarize_reasoning
    async with _locked_graph(session_id) as graph:
        if graph._load_failed:
            raise HTTPException(status_code=503, detail="Session memory could not be read.")
        if getattr(graph, "_transitions_load_failed", False):
            # Retry on a copy so a failed or cancelled read cannot clear live history.
            retry = copy(graph)
            await asyncio.to_thread(retry._load_transitions)
            if getattr(retry, "_transitions_load_failed", False):
                raise HTTPException(status_code=503, detail="Session decision history could not be read.")
            transitions = {t.id: t for t in retry._transitions}
            transitions.update((t.id, t) for t in graph._transitions)
            graph._transitions = list(transitions.values())
            vars(graph)["_transitions_load_failed"] = False
        return summarize_reasoning(graph)


@router.get("/api/graph/{session_id}/obsidian", dependencies=[Depends(verify_api_key), Depends(verify_session_access), Depends(app_module._check_rate_limit)])
async def get_graph_obsidian(session_id: str):
    """
    Download graph as Obsidian Canvas (.canvas) file.
    Save as <any-name>.canvas inside your Obsidian vault and open directly.
    """
    import json as _json

    async with _locked_graph(session_id) as graph:
        canvas = graph.to_obsidian_canvas()
        # The header is Latin-1 by the HTTP spec, and the id is client-supplied:
        # a Hindi or emoji session id raised while the response was built (a
        # 500), and quotes or semicolons would reach the header. Same allowlist
        # as the lock-file name.
        safe = "".join(c if (c.isascii() and (c.isalnum() or c in "-_")) else "_"
                       for c in session_id[:12])
        filename = f"tokenmizer-{safe}.canvas"
        return Response(
            content=_json.dumps(canvas, indent=2),
            media_type="application/json",
            headers={"Content-Disposition": f"attachment; filename={filename}"},
        )


@router.get("/api/graph/{session_id}/transitions", dependencies=[Depends(verify_api_key), Depends(verify_session_access), Depends(app_module._check_rate_limit)])
async def get_transitions(session_id: str):
    """Full decision transition history — trigger, reason, evidence, confidence_delta."""
    async with _locked_graph(session_id) as graph:
        return {
            "session_id": session_id,
            "transitions": [
                {
                    "id": t.id,
                    "from_label": t.from_label,
                    "to_label": t.to_label,
                    "trigger": t.trigger,
                    "reason": t.reason,
                    "evidence": t.evidence,
                    "confidence_delta": t.confidence_delta,
                    "timestamp": t.timestamp,
                    "context_line": t.to_context_line(),
                }
                for t in graph.get_transitions()
            ],
            "count": len(graph.get_transitions()),
        }


class CheckpointBody(BaseModel):
    """Optional transcript to fold into the graph before snapshotting.

    A checkpoint made without one only snapshots what earlier chat turns
    already put in the graph. The MCP tool and the CLI have no such turns
    — they run beside the conversation, not through the proxy — so their
    checkpoints claimed the session, listed it on the dashboard, and left
    it at zero nodes. Passing the transcript here is how they populate it.
    Same message shape as the chat endpoint, capped so one call cannot
    ask the extractor to chew through an unbounded history.
    """
    messages: list[app_module.ChatMessage] = Field(default_factory=list, max_length=500)


@router.post("/api/checkpoint", dependencies=[Depends(verify_api_key), Depends(verify_session_access), Depends(app_module._check_rate_limit)])
async def create_manual_checkpoint(session_id: str, body: CheckpointBody | None = None):
    """
    Create a manual checkpoint for a session, snapshotting current graph
    state. Used by `tokenmizer checkpoint <session-id>` (CLI), the MCP
    `checkpoint_session` tool, and the `/tokenmizer:checkpoint` skill.

    FOUND DURING A FINAL ACCURACY PASS: this endpoint was referenced by
    the README's API Reference table, cli.py's `checkpoint` command, AND
    the Claude Code checkpoint skill (.claude-plugin/skills/checkpoint/
    SKILL.md) — all three call `POST /api/checkpoint?session_id=...` —
    but it was never actually implemented here. Every one of those three
    callers would have gotten a 404 against the real running app. This
    wasn't a documentation typo; it was a real, consistent gap across
    three independent consumers that nothing caught because none of them
    were exercised end-to-end during the original audit.

    With a `messages` body the transcript goes through the same steps the
    chat path applies before anything touches a graph — redaction at
    ingestion, then the per-session lock so this cannot interleave with
    a background extraction for the same session — and
    `CheckpointManager.create()` extracts from it. Without a body the
    call still snapshots whatever earlier chat turns already stored,
    which is what the pre-existing callers relied on.
    """
    try:
        graph = await app_module._get_graph_async(session_id)
        raw_messages = [m.to_dict() for m in (body.messages if body else [])]
        raw_messages = redact_messages(raw_messages)
        async with app_module._get_session_lock(session_id):
            ckpt = await asyncio.to_thread(
                app_module._checkpoint_mgr.create,
                session_id=session_id,
                messages=raw_messages,
                graph=graph,
                context_pct=0.0,
                trigger="manual",
            )
        return {
            "checkpoint_id": ckpt.checkpoint_id,
            "session_id": session_id,
            "node_count": len(ckpt.graph_snapshot.get("nodes", [])),
            "resume_tokens": ckpt.resume_tokens,
            "resume_standard": ckpt.resume_standard,
            "resume_critical": ckpt.resume_critical,
            "resume_full": ckpt.resume_full,
            "trigger": ckpt.trigger,
        }
    except Exception as e:
        raise _internal_error(f"Manual checkpoint failed for session {session_id}", e) from e


@router.get("/api/sessions", dependencies=[Depends(verify_api_key), Depends(app_module._check_rate_limit)])
async def list_sessions(request: Request, limit: int = 100):
    """The caller's sessions, with size and recency, newest first.

    Scoped by ownership: graph_memory.db holds every principal's sessions in
    one file, and listing from it would show one API key's sessions to
    another. So the list comes from the ownership store, and per-session
    detail is read only for ids the caller owns. This is what the dashboard
    renders — it used to show a hard-coded demo legend because nothing could
    tell it which sessions existed.
    """
    principal = getattr(request.state, "principal", None)
    if principal is None:
        raise HTTPException(status_code=503,
                            detail="Session access could not be evaluated — request rejected.")
    try:
        owned = app_module._ownership.sessions_for(principal)
    except OwnershipUnavailable as e:
        logger.error(f"Ownership store unavailable listing sessions: {e}")
        raise HTTPException(status_code=503,
                            detail="Session ownership state unavailable.") from e

    # Counted in SQLite, not by building a GraphMemory per session: the
    # dashboard polls this every 15 seconds, and loading every graph a
    # principal ever made each time pushed real sessions out of the cache.
    from tokenmizer.graph_memory.persistence import session_summaries
    summaries = await asyncio.to_thread(
        session_summaries, app_module.settings.graph_checkpoint.storage_dir, owned)
    sessions = []
    for session_id in owned:
        row = summaries.get(session_id, {})
        cached = app_module._graph_cache.get(session_id)
        if cached is not None:
            # In memory and possibly ahead of disk by one flush interval.
            stats = cached.stats()
            row = {"node_count": stats["node_count"], "edge_count": stats["edge_count"],
                   "by_type": stats["by_type"],
                   "updated_at": max((n.updated_at for n in cached._nodes.values()),
                                     default=0.0)}
        sessions.append({
            "session_id": session_id,
            "node_count": row.get("node_count", 0),
            "edge_count": row.get("edge_count", 0),
            "by_type": row.get("by_type", {}),
            "updated_at": row.get("updated_at", 0.0),
            "graph_url": f"/api/graph/{session_id}/html",
        })
    sessions.sort(key=lambda s: s["updated_at"], reverse=True)
    total = len(sessions)
    return {"sessions": sessions[:limit], "count": total}


@router.get("/api/checkpoints/{session_id}", dependencies=[Depends(verify_api_key), Depends(verify_session_access), Depends(app_module._check_rate_limit)])
async def list_checkpoints(session_id: str, response: Response):
    try:
        return app_module._checkpoint_mgr.list_checkpoints(session_id, raise_on_error=True)
    except CheckpointReadError:
        response.headers.update(_CHECKPOINT_UNAVAILABLE_HEADERS)
        return []


@router.get(
    "/api/checkpoints/{session_id}/diff",
    dependencies=[Depends(verify_api_key), Depends(verify_session_access), Depends(app_module._check_rate_limit)],
)
def get_checkpoint_diff(session_id: str, from_checkpoint_id: str | None = None):
    """Show what changed from an earlier checkpoint to the session's latest saved checkpoint."""
    diff = app_module._checkpoint_mgr.get_latest_diff(session_id, from_checkpoint_id=from_checkpoint_id)
    if diff is None:
        detail = (
            "Two saved checkpoints are required."
            if from_checkpoint_id is None
            else "No earlier checkpoint with that ID exists in this session."
        )
        raise HTTPException(status_code=404, detail=detail)
    return diff


_INVALIDATE_MIN_LABEL_LEN = 3  # matches validator.py's own noise-pattern floor (<=3 chars = noise)


@router.post("/api/decision/invalidate", dependencies=[Depends(verify_api_key), Depends(verify_session_access), Depends(app_module._check_rate_limit)])
async def invalidate_decision(
    session_id: str,
    decision_label: str | None = None,
    node_id: str | None = None,
    reason: str = "",
):
    """
    Mark a decision as INVALIDATED (red) — explicitly wrong or cancelled.
    Use when a decision was made that turned out to be incorrect.
    History is preserved; decision is flagged as a warning in future resumes.

    Provide EITHER node_id (precise — targets exactly one node, e.g. an
    id copied from /api/graph/{session_id}/viz or /transitions) OR
    decision_label (fuzzy — word-boundary substring match against active
    decision labels; may match more than one node, all of which are
    returned in affected_nodes).

    decision_label must not be matched with a raw substring
    check (`label_lower in node.label.lower()`) and had no minimum
    length — `decision_label=""` is a substring of every label, so an
    empty (or accidentally-empty, e.g. a client bug that sends "") value
    invalidated EVERY active decision in the session in one call. A short
    label caused a milder version of the same problem: "sql" would match
    "PostgreSQL" AND "SQLAlchemy" AND any future "MySQL" decision as a
    side effect of literal substring containment, not because they're
    actually related. Fixed by requiring a minimum length and matching on
    a WORD-BOUNDARY substring instead of a raw one.
    """
    if node_id is None and (decision_label is None or
                            len(decision_label.strip()) < _INVALIDATE_MIN_LABEL_LEN):
        raise HTTPException(
            status_code=400,
            detail=(f"decision_label must be at least {_INVALIDATE_MIN_LABEL_LEN} "
                    f"characters (a shorter value matches too many unrelated "
                    f"decisions to safely invalidate) — or pass node_id for a "
                    f"precise, single-node match."),
        )
    try:
        import re

        from tokenmizer.graph_memory.graph import NodeStatus, NodeType
        async with _locked_graph(session_id) as graph:

            invalidated: list[dict] = []
            now = time.time()
            stamp = f"Invalidated: {reason[:100]}" if reason else "Explicitly invalidated"

            if node_id is not None:
                node = graph._nodes.get(node_id)
                if (node is not None and node.type == NodeType.DECISION
                        and node.status == NodeStatus.COMPLETED):
                    node.status = NodeStatus.INVALIDATED
                    # Without valid_until, /history?at_time= still reported
                    # the decision as in force after it was withdrawn.
                    node.valid_until = now
                    node.summary = stamp
                    invalidated.append({"node_id": node_id, "label": node.label})
            else:
                assert decision_label is not None  # checked at the top of the route
                label_lower = decision_label.lower().strip()
                pattern = re.compile(r'\b' + re.escape(label_lower) + r'\b')
                # Only ACTIVE (COMPLETED) decisions are eligible: matching
                # across all statuses would let a label overwrite SUPERSEDED
                # history nodes with INVALIDATED, destroying their
                # supersession record. The response lists every affected node
                # so multi-matches are visible.
                for nid, node in graph._nodes.items():
                    if (node.type == NodeType.DECISION and
                            node.status == NodeStatus.COMPLETED and
                            pattern.search(node.label.lower())):
                        node.status = NodeStatus.INVALIDATED
                        node.valid_until = now
                        node.summary = stamp
                        invalidated.append({"node_id": nid, "label": node.label})

            if not invalidated:
                target = node_id if node_id is not None else decision_label
                raise HTTPException(
                    status_code=404,
                    detail=(f"No ACTIVE decision matching '{target}' found in "
                            f"session '{session_id}' (superseded/archived decisions "
                            f"are not invalidatable — they are already inactive)")
                )
            # direct node mutation above bypasses add_node's dirty-tracking —
            # force=True is required here or this write is silently skipped
            # (caught in a final accuracy pass; same class of bug the
            # eviction path and prune() were already protected against).
            # _persist() now returns bool  — check it, since claiming
            # "status": "invalidated" while the write actually failed is the
            # same silent-data-loss pattern this whole audit is about.
            if not graph._persist(force=True):
                raise HTTPException(
                    status_code=500,
                    detail=(f"Decision(s) marked invalidated in memory, but the "
                            f"write to disk FAILED for session '{session_id}' — "
                            f"the change did not persist and will be lost on "
                            f"restart or cache eviction. Retry the request."),
                )
            return {
                "session_id": session_id,
                "invalidated": node_id if node_id is not None else decision_label,
                "affected_nodes": invalidated,
                "reason": reason,
                "status": "invalidated",
            }
    except HTTPException:
        raise
    except Exception as e:
        raise _internal_error("Invalidate decision failed", e) from e


@router.delete("/api/session/{session_id}", dependencies=[Depends(verify_api_key), Depends(verify_session_access), Depends(app_module._check_rate_limit)])
async def delete_session(session_id: str):
    """Delete everything stored for one session: graph, cold storage,
    transitions, checkpoints, archived turns, cached answers and the
    ownership record. There was no way to do this at all; every session
    lived forever."""
    try:
        removed = await app_module.delete_session_data(session_id)
    except Exception as e:
        raise _internal_error(f"Deleting session {session_id} failed", e) from e
    return {"session_id": session_id, "deleted": removed}


@router.get("/api/session/{session_id}/export", dependencies=[Depends(verify_api_key), Depends(verify_session_access), Depends(app_module._check_rate_limit)])
async def export_session(session_id: str) -> SessionMemory:
    """Export the session's live graph and decision history as JSON."""
    async with _locked_graph(session_id) as graph:
        if graph._load_failed:
            raise HTTPException(status_code=503, detail="Session memory could not be read.")
        transitions = graph.get_transitions()
        if graph._transitions_load_failed:
            saved = await asyncio.to_thread(read_transitions, graph)
            if saved is None:
                raise HTTPException(status_code=503, detail="Session decision history could not be read.")
            # This is an export view. A live transition may not have reached SQLite yet.
            by_id = {transition.id: transition for transition in saved}
            by_id.update((transition.id, transition) for transition in transitions)
            transitions = sorted(by_id.values(), key=lambda transition: transition.timestamp, reverse=True)
        bundle = export_session_memory(graph, transitions=transitions)
    if bundle is None:
        raise HTTPException(status_code=404, detail="No graph memory to export in this session.")
    return bundle


def _save_imported_session(bundle: SessionMemory, principal: str) -> str:
    session_id = f"import-{uuid.uuid4().hex}"
    graph = app_module._new_graph(session_id)
    import_session_memory(graph, bundle)
    # Publish the session to the caller only after the entire graph is durable.
    try:
        if app_module._ownership.claim(session_id, principal) != principal:
            raise OwnershipUnavailable("Could not claim the imported session.")
    except OwnershipUnavailable:
        # A claim can commit before its readback fails. Attempt both
        # cleanups independently and keep the original ownership error.
        try:
            delete_session_rows(graph._db_path.parent, session_id)
        except Exception:
            logger.exception("Could not remove graph rows for failed import %s", session_id)
        try:
            app_module._ownership.release(session_id, principal=principal)
        except Exception:
            logger.exception("Could not release ownership for failed import %s", session_id)
        raise
    return session_id


@router.post("/api/sessions/import", status_code=201, dependencies=[Depends(verify_api_key), Depends(app_module._check_rate_limit)])
async def import_session(request: Request, bundle: SessionMemory):
    """Import a graph into a new session owned by the authenticated caller."""
    try:
        session_id = await asyncio.to_thread(_save_imported_session, bundle, request.state.principal)
    except SessionImportError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except OwnershipUnavailable as e:
        logger.error("Session import ownership failed: %s", e)
        raise HTTPException(status_code=503, detail="Session ownership state unavailable.") from e
    except Exception as e:
        raise _internal_error("Session import failed", e) from e
    return {"session_id": session_id}


@router.get("/api/session/{session_id}/archive", dependencies=[Depends(verify_api_key), Depends(verify_session_access), Depends(app_module._check_rate_limit)])
async def search_archive(session_id: str, q: str = "", limit: int = 5):
    """Turns windowing stopped sending, verbatim. With `q`, the ones that
    match it best; without, only how many there are."""
    archive = app_module._get_archive()
    if archive is None:
        return {"session_id": session_id, "enabled": False, "turns": [], "count": 0}
    count = await asyncio.to_thread(archive.count, session_id)
    turns = (await asyncio.to_thread(archive.search, session_id, q, max(1, min(limit, 50)))
             if q.strip() else [])
    return {"session_id": session_id, "enabled": True, "count": count, "turns": turns}


@router.get("/api/graph/{session_id}/pruned", dependencies=[Depends(verify_api_key), Depends(verify_session_access), Depends(app_module._check_rate_limit)])
async def list_pruned_nodes(session_id: str):
    """Nodes moved to cold storage when the session passed its node cap."""
    graph = await app_module._get_graph_async(session_id)
    nodes = await asyncio.to_thread(graph.pruned_nodes)
    return {"session_id": session_id, "nodes": nodes, "count": len(nodes)}


@router.post("/api/graph/{session_id}/restore", dependencies=[Depends(verify_api_key), Depends(verify_session_access), Depends(app_module._check_rate_limit)])
async def restore_pruned_node(session_id: str, node_id: str):
    """Put one pruned node back into the live graph."""
    graph = await app_module._get_graph_async(session_id)
    async with app_module._get_session_lock(session_id):
        ok = await asyncio.to_thread(graph.restore_node, node_id)
    if not ok:
        raise HTTPException(status_code=404,
                            detail=f"No pruned node {node_id!r} in session {session_id!r}.")
    return {"session_id": session_id, "restored": node_id}


def _live_resume(graph, level: str, next_action: str = "") -> str:
    """A resume block built from the graph as it is NOW, at the same three
    tiers a checkpoint stores. Same builders, so the two sources read
    identically to the client."""
    mgr = app_module._checkpoint_mgr
    if level == "critical":
        return mgr._build_critical(graph, next_action)
    if level == "full":
        return mgr._build_full(graph, [], next_action)
    return mgr._build_standard(graph, next_action)


@router.get("/api/resume/{session_id}", dependencies=[Depends(verify_api_key), Depends(verify_session_access), Depends(app_module._check_rate_limit)])
async def get_resume(session_id: str, response: Response, level: str = "standard"):
    """Get resume context for a session. level: critical | standard | full

    Source of truth is the graph, not the checkpoint table. A checkpoint is
    a snapshot taken at one moment; the graph is persisted on every turn.
    Two cases used to return the wrong thing here:

    - No checkpoint at all -> 404, even when the session had a full graph.
      The auto-checkpoint trigger measures the request AFTER windowing
      (see api/app.py), and windowing keeps the request small, so on a
      default config a long proxy session often never crosses the
      threshold and never gets a checkpoint. "No checkpoint found" was
      then the answer to a session with hours of memory in it.
    - A checkpoint older than the graph -> the stale snapshot, with every
      decision made since silently missing.

    Now: if the graph has been updated since the latest checkpoint (or
    there is none), the block is built live from the graph and the
    response says `source: "live_graph"`. The checkpoint's own
    "Continue from" hint is kept when one exists, since the graph does
    not record the last request. 404 only when there is neither a
    checkpoint nor a single node.
    """
    try:
        if level not in ("critical", "standard", "full"):
            level = "standard"
        checkpoint_read_failed = False
        try:
            ckpt = app_module._checkpoint_mgr.get_latest(session_id, raise_on_error=True)
        except CheckpointReadError:
            checkpoint_read_failed = True
            ckpt = None

        async with _locked_graph(session_id) as graph:
            live_nodes = [n for n in graph._nodes.values() if not n._evicted]

            if not ckpt and not live_nodes:
                if checkpoint_read_failed:
                    raise HTTPException(
                        status_code=503,
                        detail="Checkpoint history is temporarily unavailable.",
                        headers=_CHECKPOINT_UNAVAILABLE_HEADERS,
                    )
                raise HTTPException(
                    status_code=404,
                    detail="No checkpoint found for session, and its graph memory is "
                           "empty — nothing has been recorded under this session_id yet.",
                )

            # Compare state rather than timestamps: a real update can occur
            # within the same second as checkpoint creation. Older checkpoints
            # have no state identity, so prefer their live graph when available.
            use_live = live_nodes and (
                ckpt is None
                or not ckpt.graph_state_hash
                or app_module._checkpoint_mgr.graph_state_hash(graph) != ckpt.graph_state_hash
            )
            if use_live:
                text = _live_resume(graph, level, ckpt.next_action if ckpt else "")
                source = "live_graph"
            else:
                assert ckpt is not None  # use_live is False only when a checkpoint exists
                resume_map = {
                    "critical": ckpt.resume_critical,
                    "standard": ckpt.resume_standard,
                    "full": ckpt.resume_full,
                }
                text = resume_map.get(level, ckpt.resume_standard)
                source = "checkpoint"
            if checkpoint_read_failed:
                response.headers.update(_CHECKPOINT_UNAVAILABLE_HEADERS)
            return {
                "session_id": session_id,
                "checkpoint_id": ckpt.checkpoint_id if ckpt else None,
                "source": source,
                "level": level,
                "resume_context": text,
                "token_count": count_tokens(text),
            }
    except HTTPException:
        raise
    except Exception as e:
        raise _internal_error(f"Resume failed for {session_id}", e) from e
