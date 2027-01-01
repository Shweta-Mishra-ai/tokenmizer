from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import asdict, replace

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


@pytest.mark.parametrize(("collection", "field"), [
    ("nodes", "label"), ("nodes", "summary"), ("transitions", "from_label"),
    ("transitions", "to_label"), ("transitions", "trigger"), ("transitions", "reason"),
    ("transitions", "evidence"),
])
def test_import_rejects_fields_flagged_by_memory_safety_check(client, source, monkeypatch, collection, field):
    from tokenmizer.graph_memory import portability

    bundle = client.get(f"/api/session/{_SOURCE}/export", headers=_OWNER).json()
    sentinel = "review-test-marker"
    monkeypatch.setattr(portability, "is_injection_text", lambda value: value == sentinel)
    bundle[collection][0][field] = sentinel
    response = client.post(_IMPORT, json=bundle, headers=_OWNER)
    assert response.status_code == 422, response.text
    assert sentinel not in response.text
    assert [row["session_id"] for row in client.get("/api/sessions", headers=_OWNER).json()["sessions"]] == [_SOURCE]


def test_export_retries_without_overwriting_live_history(client, source, monkeypatch):
    _, transition = source
    connect = GraphMemory._db_connect
    fail = True

    def db_connect(graph):
        conn = connect(graph)
        if fail:
            def check(operation, table, *_):
                if operation == sqlite3.SQLITE_READ and table == "decision_transitions":
                    return sqlite3.SQLITE_DENY
                return sqlite3.SQLITE_OK
            conn.set_authorizer(check)
        return conn

    monkeypatch.setattr(GraphMemory, "_db_connect", db_connect)
    app_module._graph_cache.clear()
    url = f"/api/session/{_SOURCE}/export"
    response = client.get(url, headers=_OWNER)
    assert response.status_code == 503, response.text

    cached = app_module._graph_cache[_SOURCE]
    live = replace(transition, id="live-only", reason="Newly recorded in memory")
    cached._transitions.append(live)
    response = client.get(url, headers=_OWNER)
    assert response.status_code == 503, response.text
    assert response.json()["detail"] == "Session decision history could not be read."
    assert cached.get_transitions() == [live]
    assert cached._transitions_load_failed

    fail = False
    response = client.get(url, headers=_OWNER)
    assert response.status_code == 200, response.text
    assert {t["id"] for t in response.json()["transitions"]} == {transition.id, live.id}
    assert cached.get_transitions() == [live]
    assert cached._transitions_load_failed


@pytest.mark.parametrize(("field", "value"), [
    ("from_label", "x" * 121), ("to_label", "x" * 121), ("trigger", "x" * 301),
    ("reason", "x" * 301), ("evidence", "x" * 301), ("timestamp", 10**12),
    ("timestamp", -1), ("confidence_delta", 1.01),
])
def test_import_rejects_invalid_transition_values(client, source, field, value):
    bundle = client.get(f"/api/session/{_SOURCE}/export", headers=_OWNER).json()
    bundle["transitions"][0][field] = value
    response = client.post(_IMPORT, json=bundle, headers=_OWNER)
    assert response.status_code == 422, response.text
    assert [row["session_id"] for row in client.get("/api/sessions", headers=_OWNER).json()["sessions"]] == [_SOURCE]


def test_import_rejects_excess_transitions(client, source):
    bundle = client.get(f"/api/session/{_SOURCE}/export", headers=_OWNER).json()
    original, = bundle["transitions"]
    bundle["transitions"] = [{**original, "id": f"transition-{i}"} for i in range(2001)]
    response = client.post(_IMPORT, json=bundle, headers=_OWNER)
    assert response.status_code == 422, response.text
    assert "transition limit" in response.json()["detail"]


@pytest.mark.parametrize("field", ["from_decision_id", "to_decision_id"])
def test_import_rejects_transition_referencing_a_non_decision(client, source, field):
    bundle = client.get(f"/api/session/{_SOURCE}/export", headers=_OWNER).json()
    bundle["transitions"][0][field] = next(n["id"] for n in bundle["nodes"] if n["type"] == "task")
    response = client.post(_IMPORT, json=bundle, headers=_OWNER)
    assert response.status_code == 422, response.text
    assert "decision" in response.json()["detail"]


def test_import_rejects_out_of_range_edge_weight(client, source):
    bundle = client.get(f"/api/session/{_SOURCE}/export", headers=_OWNER).json()
    bundle["edges"][0]["weight"] = 1.01
    response = client.post(_IMPORT, json=bundle, headers=_OWNER)
    assert response.status_code == 422, response.text


def test_portability_validator_rejects_invalid_unicode_directly(client, source):
    from tokenmizer.graph_memory.portability import (
        SessionImportError,
        SessionMemory,
        _validate_import,
    )

    bundle = SessionMemory.model_validate(client.get(f"/api/session/{_SOURCE}/export", headers=_OWNER).json())
    bundle.nodes[0].summary = chr(0xD800)
    with pytest.raises(SessionImportError, match="invalid Unicode"):
        _validate_import(bundle, 500)


def test_release_for_failed_import_leaves_another_owner(tmp_path):
    ownership = OwnershipStore(str(tmp_path))
    assert ownership.claim("session", "existing-owner") == "existing-owner"
    assert ownership.release("session", principal="failed-import-owner") == 0
    assert ownership.owner_of("session") == "existing-owner"


@pytest.mark.parametrize(("field", "value"), [
    ("label", "x" * 121), ("summary", "x" * 301), ("confidence", -0.01), ("importance", 1.01),
    ("summary", "\ud800"), ("created_at", -1), ("updated_at", 10**12), ("valid_from", 10**12),
    ("valid_until", 10**12), ("last_decayed_at", 10**12), ("turn", -1), ("seq", 2**31),
])
def test_import_validates_node_limits_and_unicode(client, source, field, value):
    import json

    bundle = client.get(f"/api/session/{_SOURCE}/export", headers=_OWNER).json()
    bundle["nodes"][0][field] = value
    response = client.post(_IMPORT, content=json.dumps(bundle), headers={**_OWNER, "Content-Type": "application/json"})
    assert response.status_code == 422, response.text


def test_import_rejects_excess_nodes(client, source, monkeypatch):
    bundle = client.get(f"/api/session/{_SOURCE}/export", headers=_OWNER).json()
    monkeypatch.setattr(app_module.settings.graph_checkpoint, "max_nodes", 1)
    response = client.post(_IMPORT, json=bundle, headers=_OWNER)
    assert response.status_code == 422, response.text


def test_import_remaps_aliased_ids_and_retains_graph_relationships(client, source, tmp_path):
    graph, _ = source
    bundle = client.get(f"/api/session/{_SOURCE}/export", headers=_OWNER).json()
    aliases = {node["id"]: f"portable-alias-{index}" for index, node in enumerate(bundle["nodes"])}
    for node in bundle["nodes"]:
        node["id"] = aliases[node["id"]]
    for edge in bundle["edges"]:
        edge["source_id"] = aliases[edge["source_id"]]
        edge["target_id"] = aliases[edge["target_id"]]
    for transition in bundle["transitions"]:
        transition["from_decision_id"] = aliases[transition["from_decision_id"]]
        transition["to_decision_id"] = aliases[transition["to_decision_id"]]

    response = client.post(_IMPORT, json=bundle, headers=_OWNER)
    assert response.status_code == 201, response.text
    reopened = GraphMemory(response.json()["session_id"], storage_dir=str(tmp_path))
    assert set(reopened._nodes) == set(graph._nodes)
    assert {tuple(asdict(edge).values()) for edge in reopened._edges} == {
        tuple(asdict(edge).values()) for edge in graph._edges
    }
    transition, = reopened.get_transitions()
    assert reopened._nodes[transition.from_decision_id].label == transition.from_label
    assert reopened._nodes[transition.to_decision_id].label == transition.to_label


def test_import_rejects_duplicate_canonical_nodes(client, source):
    bundle = client.get(f"/api/session/{_SOURCE}/export", headers=_OWNER).json()
    bundle["nodes"].append({**bundle["nodes"][0], "id": "another-portable-id"})
    response = client.post(_IMPORT, json=bundle, headers=_OWNER)
    assert response.status_code == 422, response.text


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_import_releases_committed_owner_after_claim_readback_fails(client, source, tmp_path, monkeypatch, caplog, cleanup_fails):
    from tokenmizer.api import routes_graph

    bundle = client.get(f"/api/session/{_SOURCE}/export", headers=_OWNER).json()
    ownership = app_module._ownership
    claim = ownership.claim
    new_ids = []

    def claim_then_fail(session_id, principal):
        assert claim(session_id, principal) == principal
        new_ids.append(session_id)
        raise OwnershipUnavailable("forced claim readback failure")

    def fail_cleanup(*args):
        raise sqlite3.OperationalError("forced graph cleanup failure")

    monkeypatch.setattr(ownership, "claim", claim_then_fail)
    if cleanup_fails:
        monkeypatch.setattr(routes_graph, "delete_session_rows", fail_cleanup)
    response = client.post(_IMPORT, json=bundle, headers=_OWNER)
    assert response.status_code == 503, response.text
    assert response.json()["detail"] == "Session ownership state unavailable."
    imported, = new_ids
    assert ownership.owner_of(imported) is None
    assert "forced claim readback failure" in caplog.text
    if cleanup_fails:
        assert imported in caplog.text and "forced graph cleanup failure" in caplog.text
    else:
        with closing(sqlite3.connect(tmp_path / "graph_memory.db")) as conn:
            assert conn.execute("SELECT DISTINCT session_id FROM graph_nodes").fetchall() == [(_SOURCE,)]
