from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import asdict

import pytest
from fastapi.testclient import TestClient

from tokenmizer.api import app as app_module
from tokenmizer.checkpoints.manager import CheckpointManager
from tokenmizer.graph_memory.graph import GraphMemory
from tokenmizer.graph_memory.types import DecisionTransition, EdgeType, NodeStatus, NodeType
from tokenmizer.security.ownership import OwnershipStore, OwnershipUnavailable

_OWNER = {"X-API-Key": "owner-test-key"}
_OTHER = {"X-API-Key": "other-test-key"}
_SOURCE = "portability-source"
_IMPORT = "/api/sessions/import"


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.settings, "api_key", "")
    monkeypatch.setattr(app_module.settings, "api_keys", ["owner-test-key", "other-test-key"])
    monkeypatch.setattr(app_module.settings.graph_checkpoint, "storage_dir", str(tmp_path))
    monkeypatch.setattr(app_module, "_ownership", OwnershipStore(str(tmp_path)))
    monkeypatch.setattr(app_module, "_checkpoint_mgr", CheckpointManager(str(tmp_path)))
    app_module._graph_cache.clear()
    with TestClient(app_module.app) as test_client:
        yield test_client


@pytest.fixture
def source(client, tmp_path):
    graph = GraphMemory(_SOURCE, storage_dir=str(tmp_path))
    previous = graph.add_node(NodeType.DECISION, "Use Redis for the event queue", NodeStatus.COMPLETED)
    current = graph.add_node(NodeType.DECISION, "Use Kafka for the event queue", NodeStatus.COMPLETED)
    pending = graph.add_node(NodeType.TASK, "Verify replay after a broker restart", NodeStatus.PENDING)
    graph._nodes[previous].status = NodeStatus.SUPERSEDED
    graph.add_edge(current, previous, EdgeType.SUPERSEDES)
    graph.add_edge(pending, current, EdgeType.DEPENDS_ON)
    transition = DecisionTransition(
        id="queue-switch", session_id=_SOURCE, from_decision_id=previous, to_decision_id=current,
        from_label=graph._nodes[previous].label, to_label=graph._nodes[current].label,
        trigger="replay requirement", reason="Kafka keeps replayable events", evidence="Replay is required",
        confidence_delta=0.1,
    )
    graph._persist_transition(transition)
    assert graph._persist(force=True)
    response = client.post("/api/checkpoint", params={"session_id": _SOURCE}, headers=_OWNER)
    assert response.status_code == 200, response.text
    return graph, transition


def test_export_import_resumes_with_the_same_memory_after_reload(client, source, tmp_path):
    graph, transition = source
    before = client.get(f"/api/resume/{_SOURCE}", headers=_OWNER)
    export = client.get(f"/api/session/{_SOURCE}/export", headers=_OWNER)
    assert export.status_code == 200, export.text
    assert export.json()["version"] == 1

    created = client.post(_IMPORT, json=export.json(), headers=_OWNER)
    assert created.status_code == 201, created.text
    destination = created.json()["session_id"]
    assert destination != _SOURCE

    app_module._graph_cache.clear()
    resumed = client.get(f"/api/resume/{destination}", headers=_OWNER)
    assert resumed.status_code == 200, resumed.text
    assert resumed.json()["source"] == "live_graph"
    assert resumed.json()["resume_context"] == before.json()["resume_context"]
    assert "Use Kafka" in resumed.json()["resume_context"]
    assert "Verify replay after a broker restart" in resumed.json()["resume_context"]

    reopened = GraphMemory(destination, storage_dir=str(tmp_path))
    assert reopened._nodes == graph._nodes
    assert {tuple(asdict(edge).values()) for edge in reopened._edges} == {
        tuple(asdict(edge).values()) for edge in graph._edges
    }
    copied = asdict(reopened.get_transitions()[0])
    assert copied.pop("id") != transition.id
    assert copied.pop("session_id") == destination
    assert copied == {k: v for k, v in asdict(transition).items() if k not in {"id", "session_id"}}
    assert GraphMemory(_SOURCE, storage_dir=str(tmp_path)).get_transitions() == [transition]
    assert client.get(f"/api/resume/{destination}", headers=_OTHER).status_code == 404


def test_portability_enforces_ownership_and_validates_graph(client, source):
    path = f"/api/session/{_SOURCE}/export"
    assert client.get(path).status_code == 401
    assert client.get(path, headers=_OTHER).status_code == 404
    bundle = client.get(path, headers=_OWNER).json()
    assert client.post(_IMPORT, json=bundle).status_code == 401
    invalid_version = {**bundle, "version": 2}
    assert client.post(_IMPORT, json=invalid_version, headers=_OWNER).status_code == 422
    bundle["edges"][0]["target_id"] = "missing"
    assert client.post(_IMPORT, json=bundle, headers=_OWNER).status_code == 422
    assert [row["session_id"] for row in client.get("/api/sessions", headers=_OWNER).json()["sessions"]] == [_SOURCE]


def test_failed_transition_write_rolls_back_the_entire_import(client, source, tmp_path):
    bundle = client.get(f"/api/session/{_SOURCE}/export", headers=_OWNER).json()
    with closing(sqlite3.connect(tmp_path / "graph_memory.db")) as conn, conn:
        conn.execute(
            """CREATE TRIGGER fail_import BEFORE INSERT ON decision_transitions
               WHEN NEW.session_id != 'portability-source'
               BEGIN SELECT RAISE(ABORT, 'forced transition write failure'); END"""
        )

    response = client.post(_IMPORT, json=bundle, headers=_OWNER)
    assert response.status_code == 500, response.text
    assert "forced transition write failure" not in response.text
    with closing(sqlite3.connect(tmp_path / "graph_memory.db")) as conn:
        for table in ("graph_nodes", "graph_edges", "graph_meta", "decision_transitions"):
            assert conn.execute(f"SELECT DISTINCT session_id FROM {table}").fetchall() == [(_SOURCE,)]
    assert [row["session_id"] for row in client.get("/api/sessions", headers=_OWNER).json()["sessions"]] == [_SOURCE]


def test_failed_ownership_write_leaves_no_imported_graph(client, source, monkeypatch, tmp_path):
    bundle = client.get(f"/api/session/{_SOURCE}/export", headers=_OWNER).json()

    def unavailable(*args):
        raise OwnershipUnavailable("forced ownership write failure")

    monkeypatch.setattr(app_module._ownership, "claim", unavailable)
    response = client.post(_IMPORT, json=bundle, headers=_OWNER)
    assert response.status_code == 503, response.text
    with closing(sqlite3.connect(tmp_path / "graph_memory.db")) as conn:
        for table in ("graph_nodes", "graph_edges", "graph_meta", "decision_transitions"):
            assert conn.execute(f"SELECT DISTINCT session_id FROM {table}").fetchall() == [(_SOURCE,)]
