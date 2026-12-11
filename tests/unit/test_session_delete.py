"""
DELETE /api/session/{id}: there was no way to forget a session short of
deleting SQLite files by hand, though a session holds whatever was pasted
into it.
"""
from __future__ import annotations

import gc
import sqlite3
import time
import uuid
from contextlib import contextmanager
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient

from tokenmizer.api import app as app_module
from tokenmizer.providers.providers import LLMResponse


@pytest.fixture
def client(monkeypatch):
    fake = AsyncMock()
    fake.chat = AsyncMock(return_value=LLMResponse(
        text="Noted.", input_tokens=10, output_tokens=2, model="fake", provider="fake"))
    monkeypatch.setattr(app_module, "_get_provider", lambda: fake)
    monkeypatch.setattr(app_module.settings, "api_key", "", raising=False)
    monkeypatch.setattr(app_module.settings, "api_keys", [], raising=False)
    with TestClient(app_module.app) as c:
        yield c


def _chat(c, sid, text):
    r = c.post("/v1/chat/completions", json={
        "model": "m", "session_id": sid, "messages": [{"role": "user", "content": text}]})
    assert r.status_code == 200, r.text


def test_delete_removes_memory_checkpoints_and_ownership(client):
    sid = f"del-{uuid.uuid4().hex[:8]}"
    _chat(client, sid, "Decided: use PostgreSQL because of JSONB. My token is hunter2-secret.")
    assert client.post("/api/checkpoint", params={"session_id": sid}).status_code == 200
    assert "PostgreSQL" in client.get(f"/api/resume/{sid}").text

    r = client.delete(f"/api/session/{sid}")
    assert r.status_code == 200, r.text
    gone = r.json()["deleted"]
    assert gone["graph"] > 0 and gone["checkpoints"] >= 1

    assert sid not in app_module._graph_cache
    assert app_module._ownership.owner_of(sid) is None
    assert "PostgreSQL" not in client.get(f"/api/resume/{sid}").text
    assert app_module._checkpoint_mgr.delete_session(sid) == 0


def test_only_the_owner_may_delete(client, monkeypatch):
    sid = f"del-{uuid.uuid4().hex[:8]}"
    app_module._ownership.claim(sid, "k_someone_else")
    r = client.delete(f"/api/session/{sid}")
    assert r.status_code == 404
    assert app_module._ownership.owner_of(sid) == "k_someone_else"


def test_a_graph_object_older_than_the_delete_cannot_write_it_back(tmp_path, monkeypatch):
    """A background extraction captures the graph and waits for the session
    lock; if the delete wins the lock, the extraction then persisted the
    session straight back. Objects created before the delete are orphans."""
    from tokenmizer.graph_memory import graph as graph_module
    from tokenmizer.graph_memory import persistence
    from tokenmizer.graph_memory.graph import GraphMemory
    from tokenmizer.graph_memory.persistence import delete_session_rows
    from tokenmizer.graph_memory.types import NodeType

    # A fresh graph and a deletion can share one monotonic clock tick.
    clock = Mock(wraps=time)
    clock.monotonic.return_value = 1.0
    monkeypatch.setattr(graph_module, "time", clock)
    monkeypatch.setattr(persistence, "time", clock)
    sid = f"orphan-{uuid.uuid4().hex[:8]}"
    g = GraphMemory(sid, storage_dir=str(tmp_path))
    g.add_node(NodeType.DECISION, "Use PostgreSQL for storage")
    assert g._persist()
    delete_session_rows(str(tmp_path), sid)
    assert persistence._orphaned(g)

    g.add_node(NodeType.DECISION, "Use Redis for caching")   # late background write
    g._persist()
    assert len(GraphMemory(sid, storage_dir=str(tmp_path))._nodes) == 0

    fresh = GraphMemory(sid, storage_dir=str(tmp_path))      # the id reused afterwards
    fresh.add_node(NodeType.DECISION, "Use SQLite for tests")
    assert fresh._persist()
    g._persist()  # The old instance still cannot write after the ID is reused.
    reloaded = GraphMemory(sid, storage_dir=str(tmp_path))
    assert {node.label for node in reloaded._nodes.values()} == {"Use SQLite for tests"}


def test_cached_answers_of_the_session_are_dropped(client):
    sid = f"del-{uuid.uuid4().hex[:8]}"
    cache = app_module._cache
    cache.set("what is our db", "PostgreSQL", input_tokens=1, output_tokens=1, session_id=sid)
    assert client.delete(f"/api/session/{sid}").json()["deleted"]["cache_entries"] >= 1
    assert not any(e.scope == sid for e in cache._exact.values())


def test_graph_created_during_delete_keeps_its_writes(tmp_path, monkeypatch):
    from tokenmizer.graph_memory import persistence
    from tokenmizer.graph_memory.graph import GraphMemory, NodeType

    sid = "recreate-during-delete"
    old = GraphMemory(sid, storage_dir=str(tmp_path))
    old.add_node(NodeType.FILE, "original.py")
    assert old._persist()

    new = None
    delete_rows = persistence._delete_rows

    def recreate_during_delete(db, session_id):
        nonlocal new
        deleted = delete_rows(db, session_id)
        new = GraphMemory(session_id, storage_dir=str(tmp_path))
        return deleted

    with monkeypatch.context() as m:
        m.setattr(persistence, "_delete_rows", recreate_during_delete)
        assert persistence.delete_session_rows(tmp_path, sid) == 1

    assert new is not None
    new.add_node(NodeType.FILE, "after_delete.py")
    assert new._persist()
    reloaded = GraphMemory(sid, storage_dir=str(tmp_path))
    assert {node.label for node in reloaded._nodes.values()} == {"after_delete.py"}

    new.add_node(NodeType.FILE, "later.py")
    assert new._persist()
    old.add_node(NodeType.FILE, "stale.py")
    assert old._persist()
    reloaded = GraphMemory(sid, storage_dir=str(tmp_path))
    assert {node.label for node in reloaded._nodes.values()} == {"after_delete.py", "later.py"}


def test_failed_delete_keeps_the_current_graph_writable(tmp_path, monkeypatch):
    from tokenmizer.graph_memory import persistence
    from tokenmizer.graph_memory.graph import GraphMemory, NodeType

    graph = GraphMemory("failed-delete", storage_dir=str(tmp_path))
    graph.add_node(NodeType.FILE, "original.py")
    assert graph._persist()

    during_delete = None

    def fail_to_delete(db, session_id):
        nonlocal during_delete
        during_delete = GraphMemory(session_id, storage_dir=str(tmp_path))
        raise sqlite3.OperationalError("forced deletion failure")

    with monkeypatch.context() as m:
        m.setattr(persistence, "_delete_rows", fail_to_delete)
        with pytest.raises(sqlite3.OperationalError):
            persistence.delete_session_rows(tmp_path, graph.session_id)

    assert during_delete is not None
    graph.add_node(NodeType.FILE, "second.py")
    assert graph._persist()
    during_delete.add_node(NodeType.FILE, "third.py")
    assert during_delete._persist()
    reloaded = GraphMemory(graph.session_id, storage_dir=str(tmp_path))
    assert {node.label for node in reloaded._nodes.values()} == {
        "original.py", "second.py", "third.py"
    }

    # A successful retry invalidates graphs from both earlier generations.
    assert persistence.delete_session_rows(tmp_path, graph.session_id) == 3
    for stale in (graph, during_delete):
        stale.add_node(NodeType.FILE, "stale.py")
        assert stale._persist()
    assert not GraphMemory(graph.session_id, storage_dir=str(tmp_path))._nodes


def test_write_waiting_for_the_lock_cannot_revive_a_deleted_session(tmp_path, monkeypatch):
    from tokenmizer.graph_memory import persistence
    from tokenmizer.graph_memory.graph import GraphMemory, NodeType

    graph = GraphMemory("delete-before-write", storage_dir=str(tmp_path))
    graph.add_node(NodeType.FILE, "original.py")
    assert graph._persist()
    graph.add_node(NodeType.FILE, "late.py")
    real_lock = persistence.session_lock

    @contextmanager
    def lock_after_delete(storage_dir, session_id, **kwargs):
        # Complete the intervening delete before granting the waiting writer its lock.
        with monkeypatch.context() as m:
            m.setattr(persistence, "session_lock", real_lock)
            assert persistence.delete_session_rows(tmp_path, session_id) == 1
        with real_lock(storage_dir, session_id, **kwargs) as locked:
            yield locked

    with monkeypatch.context() as m:
        m.setattr(persistence, "session_lock", lock_after_delete)
        assert graph._persist()
    assert not GraphMemory(graph.session_id, storage_dir=str(tmp_path))._nodes



def test_session_marker_is_reclaimed_after_the_last_graph_is_gone(tmp_path):
    from tokenmizer.graph_memory import persistence
    from tokenmizer.graph_memory.graph import GraphMemory

    graph = GraphMemory("last-live-graph", storage_dir=str(tmp_path))
    key = graph._db_path.resolve(), graph.session_id
    assert persistence._SESSION_MARKERS[key] is graph._deletion_marker
    del graph
    gc.collect()
    assert key not in persistence._SESSION_MARKERS
