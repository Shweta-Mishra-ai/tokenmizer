from __future__ import annotations

import runpy
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tokenmizer.graph_memory import graph as graph_module
from tokenmizer.semantic_cache.cache import EmbeddingEngine

_MODULE = "benchmarks.graph_retrieval.query_eval"


@pytest.mark.parametrize(("args", "semantic"), [([], False), (["--semantic"], True)])
def test_benchmark_passes_retrieval_mode_to_each_graph(monkeypatch, tmp_path, args, semantic):
    graph = Mock()
    graph.query.return_value = []
    build_graph = Mock(return_value=graph)
    monkeypatch.setattr(graph_module, "GraphMemory", build_graph)
    monkeypatch.setattr(EmbeddingEngine, "get", lambda: SimpleNamespace(available=True))
    monkeypatch.setattr(tempfile, "mkdtemp", lambda **kwargs: str(tmp_path))
    monkeypatch.setattr(sys, "argv", [_MODULE, *args])

    runpy.run_module(_MODULE, run_name="__main__")

    assert graph.query.call_count == 40
    assert build_graph.call_args_list
    assert all(
        call.kwargs.get("semantic_retrieval", False) is semantic
        for call in build_graph.call_args_list
    )


def test_semantic_benchmark_exits_if_embeddings_unavailable(monkeypatch, tmp_path, capsys):
    build_graph = Mock()
    build_graph.return_value.query.return_value = []
    monkeypatch.setattr(graph_module, "GraphMemory", build_graph)
    monkeypatch.setattr(EmbeddingEngine, "get", lambda: SimpleNamespace(available=False))
    monkeypatch.setattr(tempfile, "mkdtemp", lambda **kwargs: str(tmp_path))
    monkeypatch.setattr(sys, "argv", [_MODULE, "--semantic"])

    with pytest.raises(SystemExit, match="could not load the embedding model"):
        runpy.run_module(_MODULE, run_name="__main__")

    build_graph.assert_not_called()
    assert "recall@6" not in capsys.readouterr().out
