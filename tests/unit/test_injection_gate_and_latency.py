"""
Direct tests for two behaviours this PR changed that were only covered
indirectly: the context-injection gate, and the latency benchmark refusing
to count an error answer as a latency sample.
"""
from __future__ import annotations

import asyncio

import httpx
import pytest

from tokenmizer.api.injection import _worth_injecting
from tokenmizer.graph_memory.graph import GraphMemory
from tokenmizer.graph_memory.types import NodeType


@pytest.fixture
def graph(tmp_path):
    return GraphMemory("gate", storage_dir=str(tmp_path))


def _node(graph, node_type, label):
    return graph._nodes[graph.add_node(node_type, label)]


def _query(graph, text):
    return graph._expand_with_aliases(graph._query_tokens(text))


@pytest.mark.parametrize("node_type, label", [
    (NodeType.GOAL, "Ship the billing service by Friday"),
    (NodeType.DECISION, "Use PostgreSQL for order storage"),
])
def test_goals_and_decisions_are_always_injected(graph, node_type, label):
    node = _node(graph, node_type, label)
    assert _worth_injecting(graph, node, _query(graph, "how do I centre a div"))


def test_an_unrelated_task_is_not_injected(graph):
    node = _node(graph, NodeType.TASK, "Write the quartz uploader retry loop")
    assert not _worth_injecting(graph, node, _query(graph, "how do I centre a div"))


def test_a_task_sharing_a_word_with_the_turn_is_injected(graph):
    node = _node(graph, NodeType.TASK, "Write the quartz uploader retry loop")
    assert _worth_injecting(graph, node, _query(graph, "is the uploader retry done"))


def _run_single_request(status: int, body: dict):
    from benchmarks.latency.runner import single_request

    def handler(request):
        return httpx.Response(status, json=body)

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            return await single_request(c, "hi")
    return asyncio.run(go())


@pytest.mark.parametrize("status", [429, 500, 502])
def test_an_error_answer_is_not_a_latency_sample(status):
    with pytest.raises(RuntimeError, match=f"HTTP {status}"):
        _run_single_request(status, {"detail": "nope"})


def test_a_success_reports_time_and_cache_hit():
    ms, hit = _run_single_request(200, {"tokenmizer": {"cache_hit": True}})
    assert ms >= 0 and hit is True
