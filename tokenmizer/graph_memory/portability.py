from __future__ import annotations

import sqlite3
import uuid
from dataclasses import replace
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tokenmizer.graph_memory.persistence import edge_key, insert_new_session
from tokenmizer.graph_memory.types import DecisionTransition, MemoryEdge, MemoryNode
from tokenmizer.security.redaction import redact

if TYPE_CHECKING:
    from tokenmizer.graph_memory.graph import GraphMemory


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


def export_session_memory(graph: GraphMemory) -> SessionMemory | None:
    nodes = [_redacted_node(node) for node in graph._nodes.values() if not node._evicted]
    if not nodes:
        return None
    node_ids = {node.id for node in nodes}
    return SessionMemory(
        version=1,
        nodes=nodes,
        edges=[
            replace(edge) for edge in graph._edges
            if edge.source_id in node_ids and edge.target_id in node_ids
        ],
        transitions=[_redacted_transition(t) for t in graph.get_transitions()],
    )


def import_session_memory(graph: GraphMemory, bundle: SessionMemory) -> None:
    if graph._disk_version != 0 or graph._nodes or graph._edges or graph._transitions:
        raise sqlite3.OperationalError("Could not open a fresh graph for session import.")

    graph._nodes = {node.id: _redacted_node(node) for node in bundle.nodes}
    graph._edges = bundle.edges
    graph._transitions = [
        replace(_redacted_transition(t), id=uuid.uuid4().hex, session_id=graph.session_id)
        for t in bundle.transitions
    ]
    insert_new_session(graph)
