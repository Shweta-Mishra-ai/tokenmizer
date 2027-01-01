"""
The proxy must not break the provider's prompt cache, and must use it.

Providers bill a prefix they have already seen at a fraction of the input
price, keyed on the exact bytes up to a cache marker, system prompt first.
Three things used to defeat that on every request:

1. The per-turn context block was appended to the system prompt, which is
   rendered before the conversation, so the first bytes of every request
   changed and nothing after them could be read from cache.
2. Once a session was windowed, the window slid forward one turn per
   request and rebuilt the bridge each time, so no two requests shared a
   prefix at all.
3. Only the system prompt was ever marked cacheable, never the history,
   and the per-model minimums were wrong in both directions.

These tests pin the request shape, not a price. benchmarks/savings prices
the same property end to end.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from tokenmizer.compression.window import SmartMessageWindow
from tokenmizer.graph_memory.graph import GraphMemory
from tokenmizer.providers.providers import (
    _anthropic_input,
    _cache_minimum,
    _mark_history_cacheable,
)

MARK = {"type": "ephemeral"}


# ── Per-model minimums ───────────────────────────────────────────────────────

@pytest.mark.parametrize("model,minimum", [
    ("claude-opus-4-6", 4096),
    ("claude-opus-4-5", 4096),
    ("claude-haiku-4-5", 4096),
    ("claude-opus-4-7", 2048),
    ("claude-3-5-haiku-latest", 2048),
    ("claude-opus-4-8", 1024),
    ("claude-sonnet-5", 1024),
    ("claude-sonnet-4-6", 1024),
    ("claude-opus-4-1", 1024),
    ("claude-opus-5", 512),
    ("claude-fable-5-1", 512),
])
def test_cache_minimum_matches_the_documented_table(model, minimum):
    assert _cache_minimum(model) == minimum


def test_an_unknown_model_gets_the_smallest_minimum():
    """A marker under the real minimum is ignored at no cost; a threshold
    set too high silently forgoes the discount. So err low."""
    assert _cache_minimum("claude-something-new") == 512


# ── The history breakpoint ───────────────────────────────────────────────────

def test_marks_the_turn_before_the_one_being_asked():
    conv = [
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": "two"},
        {"role": "user", "content": "three"},
    ]
    out = _mark_history_cacheable(conv)
    assert out[1]["content"] == [{"type": "text", "text": "two", "cache_control": MARK}]
    assert out[2] == conv[2], "the last turn carries per-turn context; never marked"
    assert out[0] == conv[0]


def test_does_not_mutate_the_callers_messages():
    blocks = [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]
    conv = [{"role": "user", "content": blocks},
            {"role": "user", "content": "next"}]
    out = _mark_history_cacheable(conv)
    assert out[0]["content"][-1]["cache_control"] == MARK
    assert "cache_control" not in blocks[-1]
    assert conv[0]["content"] is blocks


@pytest.mark.parametrize("conv", [
    [],
    [{"role": "user", "content": "only"}],
    [{"role": "assistant", "content": "  "}, {"role": "user", "content": "q"}],
    [{"role": "assistant", "content": []}, {"role": "user", "content": "q"}],
])
def test_leaves_nothing_markable_alone(conv):
    assert _mark_history_cacheable(conv) == conv


def test_a_client_managing_its_own_cache_is_left_alone():
    """Its markers already say where its prefix is stable, and ours on top
    could exceed the provider's four-marker limit."""
    conv = [
        {"role": "user", "content": [{"type": "text", "text": "big doc",
                                      "cache_control": MARK}]},
        {"role": "assistant", "content": "read it"},
        {"role": "user", "content": "question"},
    ]
    assert _mark_history_cacheable(conv) == conv


def test_reported_prompt_includes_the_cached_part():
    """Anthropic's input_tokens is only the uncached tail. Reporting it
    alone would show a cached prompt as a small one, and the proxy would
    claim a saving the provider's cache made."""
    usage = SimpleNamespace(input_tokens=10, cache_read_input_tokens=900,
                            cache_creation_input_tokens=90)
    assert _anthropic_input(usage) == (1000, 900, 90)
    assert _anthropic_input(SimpleNamespace(input_tokens=7)) == (7, 0, 0)


# ── Stable windowing ─────────────────────────────────────────────────────────

def _session(turns: int) -> list[dict]:
    out = []
    for i in range(turns):
        out.append({"role": "user", "content": f"turn {i}: please add retries to "
                                               f"module_{i}.py and keep the tests green"})
        out.append({"role": "assistant", "content": f"Done: module_{i}.py now retries "
                                                    f"three times with backoff."})
    return out


@pytest.fixture
def graph(tmp_path):
    g = GraphMemory("stable-window", storage_dir=str(tmp_path))
    g.extract_from_messages(_session(10), incremental=False)
    return g


def _ask(window, graph, history, stable):
    return window.apply(history + [{"role": "user", "content": "next?"}],
                        graph, stable=stable)[0]


def test_consecutive_requests_share_everything_but_the_new_turns(graph):
    window = SmartMessageWindow(token_budget=400, protect_recent=4)
    history = _session(12)
    first = _ask(window, graph, history, stable=True)
    history += [{"role": "user", "content": "next?"},
                {"role": "assistant", "content": "ok"}]
    second = _ask(window, graph, history, stable=True)

    assert second[:len(first)] == first, (
        "the second request must start with the first one, byte for byte, "
        "or the provider re-bills the whole prefix"
    )
    assert second[len(first):] == history[-1:] + [{"role": "user", "content": "next?"}]


def test_the_sliding_window_is_what_broke_the_prefix(graph):
    """The same two requests without `stable`: the bridge and the first
    verbatim turn move, so the second request shares almost nothing."""
    window = SmartMessageWindow(token_budget=400, protect_recent=4)
    history = _session(12)
    first = _ask(window, graph, history, stable=False)
    history += [{"role": "user", "content": "next?"},
                {"role": "assistant", "content": "ok"}]
    second = _ask(window, graph, history, stable=False)
    assert second[:len(first)] != first


def test_recuts_when_the_verbatim_tail_outgrows_the_budget(graph):
    # The re-cut mechanics alone; whether a cut pays for itself is
    # test_a_cut_waits_until_it_pays_for_itself.
    window = SmartMessageWindow(token_budget=400, protect_recent=4, payback_ratio=0)
    history = _session(12)
    first = _ask(window, graph, history, stable=True)
    history += _session(30)[24:]            # a lot more conversation
    later = _ask(window, graph, history, stable=True)
    assert later[:len(first)] != first
    from tokenmizer.core.tokenizer import count_messages_tokens
    conv_after_bridge = [m for m in later if m.get("role") != "system"]
    assert len(conv_after_bridge) <= 4 + 1, "a fresh cut keeps protect_recent turns"
    assert count_messages_tokens(later) < count_messages_tokens(history)


def test_recuts_when_the_client_edits_history(graph, monkeypatch):
    """The frozen bridge describes the turns it replaced. If those turns
    are no longer the ones the request starts with, it no longer applies
    and must be rebuilt rather than reused."""
    window = SmartMessageWindow(token_budget=400, protect_recent=4, payback_ratio=0)
    history = _session(12)
    builds = []
    original = graph.to_context_block
    monkeypatch.setattr(graph, "to_context_block",
                        lambda **kw: builds.append(1) or original(**kw))

    _ask(window, graph, history, stable=True)
    _ask(window, graph, history + [{"role": "user", "content": "next?"},
                                   {"role": "assistant", "content": "ok"}],
         stable=True)
    assert len(builds) == 1, "an unchanged history must reuse the cut"

    edited = [dict(m) for m in history]
    edited[0]["content"] = "a different opening question entirely"
    _ask(window, graph, edited, stable=True)
    assert len(builds) == 2, "an edited history reused a bridge built for other turns"


def test_nothing_is_dropped_that_the_sliding_window_keeps(graph):
    """Holding the cut still keeps MORE verbatim, never less."""
    history = _session(12) + [{"role": "user", "content": "next?"},
                              {"role": "assistant", "content": "ok"}]
    stable_w = SmartMessageWindow(token_budget=400, protect_recent=4)
    _ask(stable_w, graph, _session(12), stable=True)
    stable = _ask(stable_w, graph, history, stable=True)
    sliding = _ask(SmartMessageWindow(token_budget=400, protect_recent=4),
                   graph, history, stable=False)
    kept_sliding = [m for m in sliding if m.get("role") != "system"]
    kept_stable = [m for m in stable if m.get("role") != "system"]
    assert kept_stable[-len(kept_sliding):] == kept_sliding


def test_two_sessions_keep_their_own_cut(tmp_path):
    """The frozen cut is per session; one session's bridge must never be
    reused for another's history."""
    window = SmartMessageWindow(token_budget=400, protect_recent=4)
    a = GraphMemory("session-a", storage_dir=str(tmp_path / "a"))
    b = GraphMemory("session-b", storage_dir=str(tmp_path / "b"))
    a.extract_from_messages(_session(10), incremental=False)
    b.extract_from_messages(_session(10), incremental=False)
    history_b = [{**m, "content": m["content"].replace("module", "service")}
                 for m in _session(12)]

    first_a = _ask(window, a, _session(12), stable=True)
    first_b = _ask(window, b, history_b, stable=True)
    again_a = _ask(window, a, _session(12) + [{"role": "user", "content": "next?"},
                                              {"role": "assistant", "content": "ok"}],
                   stable=True)
    assert again_a[:len(first_a)] == first_a
    assert all("module_" not in m["content"] for m in first_b
               if m.get("role") != "system")


# ── Which provider gets the stable window ────────────────────────────────────

@pytest.mark.parametrize("mode,provider,expected", [
    ("auto", "anthropic", True),
    ("auto", "openai", False),
    ("on", "openai", True),
    ("off", "anthropic", False),
])
def test_stable_window_mode(monkeypatch, mode, provider, expected):
    from tokenmizer.api import app as app_module
    monkeypatch.setattr(app_module.settings.memory, "stable_window", mode)
    monkeypatch.setattr(app_module.settings, "provider", provider)
    assert app_module._stable_window() is expected


# ── Where the per-turn block goes on a multimodal turn ───────────────────────

def test_a_multimodal_turn_gets_the_block_as_its_own_text_part():
    from tokenmizer.api import app as app_module
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}}
    parts = [{"type": "text", "text": "what is in this?"}, image]
    messages = [{"role": "user", "content": parts}]
    app_module._append_volatile(messages, "CONTEXT")
    assert messages[0]["content"][:2] == parts
    assert messages[0]["content"][2] == {"type": "text", "text": "CONTEXT"}
    assert len(parts) == 2, "the client's own content list was mutated"


def test_words_in_a_multimodal_turn_count_as_present():
    from tokenmizer.api import app as app_module
    from tokenmizer.graph_memory.helpers import _content_to_text
    node = type("N", (), {"label": "Use PostgreSQL for sessions", "summary": ""})()
    content = [{"type": "text", "text": "we use PostgreSQL for sessions"},
               {"type": "image_url", "image_url": {"url": "x"}}]
    words = [app_module._content_words(_content_to_text(content))]
    assert app_module._already_in_payload(node, words)


# ── The benchmark's stand-in for the provider cache ──────────────────────────
# The published savings figures rest on this simulator, so its rules are
# pinned: a prefix is read only if an earlier request wrote it, a marker
# under the minimum writes nothing, and a string and a one-block list are
# the same bytes.

def _sim():
    from benchmarks.savings.runner import _PromptCache
    return _PromptCache(minimum=5)


def _turns(n):
    return [{"role": "user" if i % 2 == 0 else "assistant",
             "content": f"message number {i} with some words in it"} for i in range(n)]


def test_simulator_reads_what_the_previous_request_wrote():
    cache = _sim()
    first = cache.bill(None, _mark_history_cacheable(_turns(3)))
    second = cache.bill(None, _mark_history_cacheable(_turns(5)))
    assert first["read"] == 0 and first["write"] > 0
    assert second["read"] == first["write"], "the marked prefix of request 1 is read back"
    assert second["total"] == second["read"] + second["write"] + second["uncached"]


def test_simulator_reads_nothing_without_markers():
    cache = _sim()
    cache.bill(None, _turns(3))
    assert cache.bill(None, _turns(5))["read"] == 0


def test_simulator_writes_nothing_under_the_minimum():
    from benchmarks.savings.runner import _PromptCache
    cache = _PromptCache(minimum=10_000)
    assert cache.bill(None, _mark_history_cacheable(_turns(3)))["write"] == 0


def test_simulator_misses_when_an_earlier_byte_changes():
    cache = _sim()
    cache.bill("system v1", _mark_history_cacheable(_turns(3)))
    assert cache.bill("system v2", _mark_history_cacheable(_turns(5)))["read"] == 0


# ── A cut must pay for itself under prompt caching ───────────────────────────

def test_a_cut_waits_until_it_pays_for_itself(graph):
    """Cutting a history only slightly over budget forces a 1.25x rewrite
    that the 0.1x reads it saves take dozens of requests to repay: on
    replayed agent sessions the proxy cost a third more than a client
    caching on its own. Under stable windowing a cut is made only when the
    history is payback_ratio times what the cut leaves."""
    from tokenmizer.core.tokenizer import count_messages_tokens
    history = _session(12)
    eager = SmartMessageWindow(token_budget=400, protect_recent=4, payback_ratio=0)
    assert count_messages_tokens(_ask(eager, graph, history, stable=True)) \
        < count_messages_tokens(history)
    patient = SmartMessageWindow(token_budget=400, protect_recent=4, payback_ratio=1000)
    assert _ask(patient, graph, history, stable=True) == history + [
        {"role": "user", "content": "next?"}]


def test_an_outgrown_cut_is_kept_while_a_new_one_would_not_pay(graph):
    """Past its limit, a held cut is still kept (and still smaller than the
    full history) when a fresh cut would not repay its rewrite."""
    from tokenmizer.core.tokenizer import count_messages_tokens
    window = SmartMessageWindow(token_budget=400, protect_recent=4, payback_ratio=0)
    first = _ask(window, graph, _session(12), stable=True)
    window.payback_ratio = 1000
    longer = _session(12) + _session(30)[24:]
    later = _ask(window, graph, longer, stable=True)
    # Everything up to the new turns is byte-identical: the provider reads it.
    assert later[:len(first) - 1] == first[:-1], "the cached prefix was rewritten"
    assert count_messages_tokens(later) < count_messages_tokens(longer)


def test_a_session_whose_cuts_do_not_last_gets_the_agent_limit(graph):
    """An agent that returns tool output as user turns has no tool role, so
    it was windowed like chat and re-cut every two or three requests. A
    held cut outgrown after fewer than four requests marks the session
    fast-growing, and it gets the agent-loop ceiling from then on."""
    window = SmartMessageWindow(token_budget=400, protect_recent=4,
                                max_tail_tokens=100_000, payback_ratio=0)
    sid = graph.session_id
    history = _session(12)
    _ask(window, graph, history, stable=True)
    assert not window._agent_like(history, sid)
    _ask(window, graph, history + _session(30)[24:], stable=True)   # outgrown at once
    assert window._agent_like(history, sid)
    assert window._tail_limit(history, sid) == 100_000
