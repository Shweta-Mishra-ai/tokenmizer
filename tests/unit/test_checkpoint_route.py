"""
POST /api/checkpoint accepts a transcript.

The route claimed the session (so it showed up in the dashboard's list)
and called CheckpointManager.create(messages=[]), so a checkpoint made
through the MCP tool or the CLI produced a listed session with zero
nodes — the most common way a user first met an empty graph page.
create() already extracts from whatever messages it is given; the route
just never passed any.
"""
from __future__ import annotations

import sqlite3

import pytest
from fastapi.testclient import TestClient

from tokenmizer.api import app as app_module
from tokenmizer.api.app import app
from tokenmizer.checkpoints.manager import CheckpointManager
from tokenmizer.graph_memory.graph import GraphMemory, NodeStatus, NodeType
from tokenmizer.security.ownership import OwnershipStore

TRANSCRIPT = [
    {"role": "user", "content": "We're building the checkout service."},
    {"role": "assistant", "content":
     "Decided: use PostgreSQL for order storage. Created internal/store/postgres.go."},
]


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.settings, "api_key", "", raising=False)
    monkeypatch.setattr(app_module.settings.graph_checkpoint, "storage_dir", str(tmp_path))
    monkeypatch.setattr(app_module, "_ownership", OwnershipStore(storage_dir=str(tmp_path)))
    app_module._graph_cache.clear()
    with TestClient(app) as c:
        yield c


def test_transcript_in_the_body_is_extracted_into_the_graph(client):
    r = client.post("/api/checkpoint?session_id=ckpt-msgs", json={"messages": TRANSCRIPT})
    assert r.status_code == 200, r.text
    assert r.json()["node_count"] >= 1

    stats = client.get("/api/graph/ckpt-msgs").json()
    assert stats["node_count"] >= 1
    assert "decision" in stats["by_type"]


def test_checkpoint_list_marks_a_failed_read_without_changing_the_array(client, monkeypatch, tmp_path):
    manager = CheckpointManager(str(tmp_path))
    monkeypatch.setattr(app_module, "_checkpoint_mgr", manager)
    session = "checkpoint-read"
    path = f"/api/checkpoints/{session}"
    status_header = "X-TokenMizer-Checkpoint-Read-Status"
    empty = client.get(path)
    assert empty.status_code == 200
    assert empty.json() == []
    assert status_header not in empty.headers

    saved = client.post("/api/checkpoint", params={"session_id": session})
    assert saved.status_code == 200

    def fail_read():
        raise sqlite3.OperationalError("database is locked")

    with monkeypatch.context() as failing:
        failing.setattr(manager, "_db_connect", fail_read)
        failed = client.get(path, headers={"Origin": "http://localhost:3000"})
        assert manager.list_checkpoints(session) == []
    assert failed.status_code == 200
    assert failed.json() == []
    assert failed.headers[status_header] == "unavailable"
    assert failed.headers["Cache-Control"] == "no-store"
    assert status_header in failed.headers["Access-Control-Expose-Headers"]

    recovered = client.get(path)
    assert recovered.status_code == 200
    assert recovered.json()[0]["checkpoint_id"] == saved.json()["checkpoint_id"]
    assert status_header not in recovered.headers


def test_checkpoint_preserves_tool_call_message_shape(client, monkeypatch, tmp_path):
    messages = [
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": "call_write", "type": "function",
            "function": {"name": "write_file", "arguments": '{"path":"src/cache.py"}'},
        }]},
        {"role": "tool", "tool_call_id": "call_write", "name": "write_file",
         "content": "Error: permission denied; token=secretvalue123456"},
    ]
    direct = GraphMemory("ckpt-direct-tool", storage_dir=str(tmp_path))
    direct.extract_from_messages(messages)
    expected_files = {n.label for n in direct._nodes.values() if n.type.value == "file"}
    assert expected_files == {"src/cache.py"}

    received = []
    create = app_module._checkpoint_mgr.create

    def capture_create(*args, **kwargs):
        received.extend(kwargs["messages"])
        return create(*args, **kwargs)

    monkeypatch.setattr(app_module._checkpoint_mgr, "create", capture_create)
    r = client.post("/api/checkpoint?session_id=ckpt-tool", json={"messages": messages})
    assert r.status_code == 200, r.text
    graph = app_module._graph_cache["ckpt-tool"]
    actual_files = {n.label for n in graph._nodes.values() if n.type.value == "file"}
    assert actual_files == expected_files
    assert received[0]["tool_calls"] == messages[0]["tool_calls"]
    assert received[1]["tool_call_id"] == "call_write"
    assert received[1]["name"] == "write_file"
    assert "secretvalue123456" not in received[1]["content"]
    assert "[REDACTED]" in received[1]["content"]


def test_transcript_is_redacted_before_it_reaches_the_graph(client):
    r = client.post("/api/checkpoint?session_id=ckpt-redact", json={"messages": [
        {"role": "user", "content": "We're building the checkout service."},
        {"role": "assistant", "content":
         "Decided: use PostgreSQL for orders, key sk-ant-api03-abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789abcdefghijklmnopqrstuvwxyz"},
    ]})
    assert r.status_code == 200, r.text
    viz = client.get("/api/graph/ckpt-redact/viz").json()
    dumped = str(viz)
    assert "sk-ant-api03-abcdefghij" not in dumped


def test_no_body_keeps_the_old_behaviour(client):
    r = client.post("/api/checkpoint?session_id=ckpt-empty")
    assert r.status_code == 200, r.text
    assert r.json()["node_count"] == 0


def test_malformed_messages_is_a_422(client):
    r = client.post("/api/checkpoint?session_id=ckpt-bad", json={"messages": "nope"})
    assert r.status_code == 422


@pytest.mark.parametrize("use_first_checkpoint", [False, True], ids=["latest-pair", "chosen-checkpoint"])
def test_checkpoint_diff_compares_saved_snapshots_after_restart(client, monkeypatch, tmp_path, use_first_checkpoint):
    manager = CheckpointManager(str(tmp_path))
    graph = GraphMemory("ckpt-diff", storage_dir=str(tmp_path))
    task_id = graph.add_node(NodeType.TASK, "Verify the checkout flow", NodeStatus.PENDING)
    first = manager.create(graph.session_id, [], graph, context_pct=0, trigger="manual")
    removed_id = graph.add_node(NodeType.FILE, "src/old_checkout.py")
    before = manager.create(graph.session_id, [], graph, context_pct=0, trigger="manual")

    # The new manager has no earlier snapshot in RAM, even when saving the next checkpoint.
    manager = CheckpointManager(str(tmp_path))
    graph._nodes[task_id].status = NodeStatus.COMPLETED
    graph._nodes[removed_id]._evicted = True
    added_id = graph.add_node(NodeType.FILE, "src/new_checkout.py")
    after = manager.create(graph.session_id, [], graph, context_pct=0, trigger="manual")
    monkeypatch.setattr(app_module, "_checkpoint_mgr", CheckpointManager(str(tmp_path)))

    params = {"from_checkpoint_id": first.checkpoint_id} if use_first_checkpoint else {}
    r = client.get("/api/checkpoints/ckpt-diff/diff", params=params)
    assert r.status_code == 200, r.text
    diff = r.json()
    expected_from = first if use_first_checkpoint else before
    assert diff["from_checkpoint_id"] == expected_from.checkpoint_id
    assert diff["to_checkpoint_id"] == after.checkpoint_id
    assert [(node["id"], node["label"]) for node in diff["added"]] == [(added_id, "src/new_checkout.py")]
    expected_removed = [] if use_first_checkpoint else [(removed_id, "src/old_checkout.py")]
    assert [(node["id"], node["label"]) for node in diff["removed"]] == expected_removed
    assert diff["status_changed"] == [
        {"id": task_id, "label": "Verify the checkout flow", "from": "pending", "to": "completed"},
    ]


def test_checkpoint_diff_requires_two_saved_checkpoints(client, monkeypatch, tmp_path):
    monkeypatch.setattr(app_module, "_checkpoint_mgr", CheckpointManager(str(tmp_path)))
    path = "/api/checkpoints/ckpt-diff-short/diff"
    assert client.get(path).status_code == 404
    assert client.post("/api/checkpoint", params={"session_id": "ckpt-diff-short"}).status_code == 200
    response = client.get(path)
    assert response.status_code == 404
    assert response.json()["detail"] == "Two saved checkpoints are required."


def test_checkpoint_diff_requires_the_session_owner(client, monkeypatch, tmp_path):
    monkeypatch.setattr(app_module, "_checkpoint_mgr", CheckpointManager(str(tmp_path)))
    monkeypatch.setattr(app_module.settings, "api_keys", ["owner-test-key", "other-test-key"])
    owner = {"X-API-Key": "owner-test-key"}
    session = "ckpt-diff-owned"
    for _ in range(2):
        result = client.post("/api/checkpoint", params={"session_id": session}, headers=owner)
        assert result.status_code == 200, result.text

    path = f"/api/checkpoints/{session}/diff"
    assert client.get(path).status_code == 401
    assert client.get(path, headers={"X-API-Key": "other-test-key"}).status_code == 404
    response = client.get(path, headers=owner)
    assert response.status_code == 200, response.text
    assert all(response.json()[key] == [] for key in ("added", "removed", "status_changed"))


def test_checkpoint_diff_requires_an_earlier_checkpoint_in_the_same_session(client, monkeypatch, tmp_path):
    monkeypatch.setattr(app_module, "_checkpoint_mgr", CheckpointManager(str(tmp_path)))
    monkeypatch.setattr(app_module.settings, "api_keys", ["owner-test-key", "other-test-key"])
    owner = {"X-API-Key": "owner-test-key"}
    latest_ids = {}
    for session, headers in (
        ("ckpt-diff-owned", owner),
        ("ckpt-diff-owned", owner),
        ("ckpt-diff-other", {"X-API-Key": "other-test-key"}),
    ):
        result = client.post("/api/checkpoint", params={"session_id": session}, headers=headers)
        assert result.status_code == 200, result.text
        latest_ids[session] = result.json()["checkpoint_id"]

    for checkpoint_id in ("missing-checkpoint", latest_ids["ckpt-diff-other"], latest_ids["ckpt-diff-owned"]):
        response = client.get(
            "/api/checkpoints/ckpt-diff-owned/diff",
            params={"from_checkpoint_id": checkpoint_id},
            headers=owner,
        )
        assert response.status_code == 404, response.text
        assert response.json()["detail"] == "No earlier checkpoint with that ID exists in this session."
