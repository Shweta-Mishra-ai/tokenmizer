"""
The output-style instruction waits for windowing's first cut.

Before that cut the proxy saves nothing on input, so the instruction's
tokens were pure overhead: +2.5% at 40 turns against a client caching its
own history. These tests drive the real request path with a fake provider.
"""
from __future__ import annotations

import uuid
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from tokenmizer.api import app as app_module
from tokenmizer.providers.providers import LLMResponse

MARKER = "preamble"   # a word the instruction contains, as test_audit_round2 uses


@pytest.fixture
def client(monkeypatch):
    fake = AsyncMock()
    fake.chat = AsyncMock(return_value=LLMResponse(
        text="ok", input_tokens=10, output_tokens=2, model="fake", provider="fake"))
    monkeypatch.setattr(app_module, "_get_provider", lambda: fake)
    monkeypatch.setattr(app_module.settings, "api_key", "", raising=False)
    monkeypatch.setattr(app_module.settings.cache, "enabled", False)
    monkeypatch.setattr(app_module.settings.terse_output, "enabled", True)
    monkeypatch.setattr(app_module.settings.terse_output, "wait_for_windowing", True)
    monkeypatch.setattr(app_module.settings.terse_output, "min_conversation_tokens", 0)
    monkeypatch.setattr(app_module.settings.memory, "max_tokens_before_summary", 600)
    monkeypatch.setattr(app_module._smart_window, "token_budget", 600)
    with TestClient(app_module.app) as c:
        yield c, fake


def _sent_text(fake) -> str:
    return "\n".join(str(m.get("content")) for m in fake.chat.call_args.kwargs["messages"])


def _turns(n: int) -> list[dict]:
    out = []
    for i in range(n):
        out += [{"role": "user", "content": f"question {i} about the order service " * 3},
                {"role": "assistant", "content": f"answer {i} " + "detail " * 25}]
    return out + [{"role": "user", "content": "and next?"}]


def test_nothing_is_added_before_the_first_cut(client):
    c, fake = client
    sent = _turns(2)
    r = c.post("/v1/chat/completions", json={
        "session_id": f"gate-{uuid.uuid4().hex[:8]}", "max_tokens": 1024,
        "messages": sent})
    assert r.status_code == 200, r.text
    assert MARKER not in _sent_text(fake)
    # Upstream exactly as the client sent it.
    got = fake.chat.call_args.kwargs["messages"]
    assert [m["content"] for m in got] == [m["content"] for m in sent]


def test_the_instruction_joins_once_windowing_cuts(client, monkeypatch):
    """It joins on the request after the first cut (the cut is made after
    the instruction is decided), and not before any cut."""
    c, fake = client
    monkeypatch.setattr(app_module._smart_window, "payback_ratio", 0)
    sid = f"gate-{uuid.uuid4().hex[:8]}"
    r = c.post("/v1/chat/completions", json={
        "session_id": sid, "max_tokens": 1024, "messages": _turns(30)})
    assert r.status_code == 200, r.text
    assert r.json()["tokenmizer"]["savings"].get("windowing", 0) > 0
    assert MARKER not in _sent_text(fake)
    c.post("/v1/chat/completions", json={
        "session_id": sid, "max_tokens": 1024, "messages": _turns(31)})
    assert MARKER in _sent_text(fake)


def test_no_instruction_while_a_cut_would_not_pay_for_itself(client):
    """Over the windowing budget but not cut (a cut would not repay its
    cache rewrite): nothing is saved, so nothing is added."""
    c, fake = client
    sid = f"gate-{uuid.uuid4().hex[:8]}"
    for n in (8, 9):
        r = c.post("/v1/chat/completions", json={
            "session_id": sid, "max_tokens": 1024, "messages": _turns(n)})
    assert r.json()["tokenmizer"]["savings"].get("windowing", 0) == 0
    assert MARKER not in _sent_text(fake)


def test_a_request_windowing_cannot_trim_never_gets_it(client):
    """No session id: no windowing, so no saving to pay for it."""
    c, fake = client
    c.post("/v1/chat/completions", json={"max_tokens": 1024, "messages": _turns(30)})
    assert MARKER not in _sent_text(fake)


def test_switching_the_gate_off_restores_the_size_threshold(client, monkeypatch):
    c, fake = client
    monkeypatch.setattr(app_module.settings.terse_output, "wait_for_windowing", False)
    c.post("/v1/chat/completions", json={
        "session_id": f"gate-{uuid.uuid4().hex[:8]}", "max_tokens": 1024,
        "messages": _turns(2)})
    assert MARKER in _sent_text(fake)
