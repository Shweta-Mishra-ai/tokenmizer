"""
What a session costs with TokenMizer in front of it, and without.

A chat client resends the whole conversation on every request. This
replays a conversation that way, through the real proxy and the real
Anthropic adapter, at several lengths, and prices what reaches the
provider. The one thing replaced is the network: the Anthropic SDK client
is swapped for a stand-in that applies the provider's documented prompt
caching rules to the exact request it is handed —

  * the cache key is the byte-exact prefix up to a `cache_control` marker,
    rendered system first, then messages;
  * a request reads the longest prefix an earlier request wrote, writes
    from there to its last marker, and pays full price for the rest;
  * a marker on a prefix shorter than the model's minimum writes nothing;
  * reads cost 0.1x the input price, 5-minute writes 1.25x.

and returns the usage block the real API would. Nothing about TokenMizer
is stubbed, so a change that breaks the cacheable prefix shows up here as
cost, which is the point.

Three columns per length:

  direct         the client talks to the provider itself and sends no
                 cache markers — what an OpenAI-shaped client pointed
                 straight at Anthropic does
  direct+cache   the same client, caching its own history the way this
                 proxy does (a marker on the turn before the last) — the
                 honest comparison for a client that already caches
  tokenmizer     the same conversation through the proxy

HONEST LIMITATIONS, read before quoting a number:

  * INPUT ONLY. The stand-in returns a fixed one-word answer, so what the
    terse prompt saves on output — its whole reason to exist — is not
    measured. Its input cost (about 50 tokens a request) IS counted, so
    the proxy is charged for it and credited nothing.
  * The conversation is real transcript text (the six captured sessions
    in benchmarks/eval/corpus) cycled to length, not one real session of
    that length. Turns are short, so the fixed per-request overhead is a
    larger share than it would be on a real coding session.
  * Cache entries never expire here; the real 5-minute TTL would turn
    some reads into writes for a client that pauses between turns.
  * Token counts come from tokenmizer.core.tokenizer, which falls back to
    a character estimate when no tokenizer can load. The run says which.
  * Whether answers stay as good once history is windowed is a quality
    question this cannot see. That needs a real model.

Run:  python -m benchmarks.savings.runner [--model claude-sonnet-5] [--turns 10 40 150 300]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

READ, WRITE = 0.1, 1.25


def _render(system, messages) -> list[tuple[str, int, bool]]:
    """(serialized block, tokens, carries a cache marker), in render order."""
    from tokenmizer.core.tokenizer import count_tokens

    blocks: list[tuple[str, int, bool]] = []

    def add(obj, text, marked):
        blocks.append((json.dumps(obj, sort_keys=True, default=str),
                       count_tokens(text or "", "claude"), marked))

    # A string is rendered exactly as one text block, marked or not, so both
    # spellings must hash the same or every marked turn looks new.
    if isinstance(system, str) and system:
        system = [{"type": "text", "text": system}]
    for b in system or []:
        add({"system": {k: v for k, v in b.items() if k != "cache_control"}},
            b.get("text", ""), "cache_control" in b)
    for m in messages:
        content = m["content"]
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        for b in content:
            text = b.get("text") or json.dumps(b.get("content", ""), default=str)
            add({"role": m["role"],
                 "block": {k: v for k, v in b.items() if k != "cache_control"}},
                text, "cache_control" in b)
    return blocks


class _PromptCache:
    """The provider side of prompt caching, as documented."""

    def __init__(self, minimum: int):
        self.minimum = minimum
        self.entries: set[str] = set()

    def bill(self, system, messages) -> dict:
        blocks = _render(system, messages)
        total = sum(t for _, t, _ in blocks)
        h = hashlib.sha256()
        prefix_hash, prefix_tokens = [], []
        running = 0
        for serialized, tokens, _ in blocks:
            h.update(serialized.encode())
            running += tokens
            prefix_hash.append(h.hexdigest())
            prefix_tokens.append(running)

        marks = [i for i, (_, _, marked) in enumerate(blocks) if marked]
        read = 0
        for i in range(len(blocks)):
            if prefix_hash[i] in self.entries and (not marks or i <= marks[-1]):
                read = prefix_tokens[i]
        write = 0
        for i in marks:
            if prefix_tokens[i] >= self.minimum:
                self.entries.add(prefix_hash[i])
                write = max(write, prefix_tokens[i] - read)
        return {"total": total, "read": read, "write": write,
                "uncached": total - read - write}


def _sent_text(system, messages) -> str:
    """Every word of the request the provider would have received."""
    parts: list[str] = []
    if isinstance(system, str):
        parts.append(system)
    for b in system or []:
        if isinstance(b, dict):
            parts.append(b.get("text", ""))
    for m in messages:
        c = m["content"]
        for b in ([{"text": c}] if isinstance(c, str) else c):
            parts.append(b.get("text") or json.dumps(b.get("content", b.get("input", "")),
                                                    default=str))
    return "\n".join(parts)


def _fake_anthropic(cache: _PromptCache, ledger: list):
    class Messages:
        async def create(self, *, model, messages, max_tokens, system=None, **kw):
            bill = cache.bill(system, messages)
            bill["sent"] = _sent_text(system, messages)
            ledger.append(bill)
            return SimpleNamespace(
                content=[SimpleNamespace(type="text", text="ok")],
                stop_reason="end_turn",
                usage=SimpleNamespace(
                    input_tokens=bill["uncached"], output_tokens=1,
                    cache_read_input_tokens=bill["read"],
                    cache_creation_input_tokens=bill["write"]),
            )

    class Client:
        def __init__(self, *a, **k):
            self.messages = Messages()

    return Client


def _cost(bill: dict) -> float:
    return bill["uncached"] + READ * bill["read"] + WRITE * bill["write"]


def _conversation(turns: int) -> list[tuple[str, str]]:
    from benchmarks.eval.corpus import load

    pairs = []
    for s in load():
        if s.origin != "real":
            continue
        ms = s.messages
        pairs += [(ms[i]["content"], ms[i + 1]["content"])
                  for i in range(0, len(ms) - 1, 2)]
    return [(f"[turn {t}] {pairs[t % len(pairs)][0]}", pairs[t % len(pairs)][1])
            for t in range(turns)]


def load_trace(path: str, max_requests: int) -> list[list[dict]]:
    return load_trace_with_actions(path, max_requests)[0]


def load_trace_with_actions(path: str, max_requests: int):
    """A Claude Code session transcript (JSONL) as the request a chat
    client would send before each assistant turn: the whole history so far,
    OpenAI-shaped, tool calls and tool results included.

    Real text, real tool output, real order. What is NOT preserved is what
    the model would have answered differently under a different prompt: the
    assistant turns replayed are the ones the transcript recorded.
    """
    history: list[dict] = []
    requests: list[list[dict]] = []
    actions: list[str] = []      # what the agent did next, per request

    def text_of(c) -> str:
        if isinstance(c, str):
            return c
        return "".join(b.get("text", "") for b in c
                       if isinstance(b, dict) and b.get("type") == "text")

    def lines():
        # Owns the handle, so the file is closed when the loop below breaks
        # early at max_requests as well as when it runs to the end.
        with open(path, encoding="utf-8") as transcript:
            yield from transcript

    for line in lines():
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if d.get("isSidechain") or d.get("type") not in ("user", "assistant"):
            continue
        m = d.get("message") or {}
        c = m.get("content")
        if m.get("role") == "user":
            if isinstance(c, list):
                for b in c:
                    if isinstance(b, dict) and b.get("type") == "tool_result":
                        out = b.get("content", "")
                        out = out if isinstance(out, str) else text_of(out) or json.dumps(out)
                        history.append({"role": "tool",
                                        "tool_call_id": b.get("tool_use_id", ""),
                                        "content": out})
            txt = text_of(c) if c else ""
            if txt.strip():
                history.append({"role": "user", "content": txt})
        elif m.get("role") == "assistant":
            requests.append([dict(x) for x in history])
            actions.append(" ".join(
                json.dumps(b.get("input", {}), default=str)
                for b in (c if isinstance(c, list) else [])
                if isinstance(b, dict) and b.get("type") == "tool_use"))
            calls = [{"id": b["id"], "type": "function",
                      "function": {"name": b.get("name", ""),
                                   "arguments": json.dumps(b.get("input", {}))}}
                     for b in (c if isinstance(c, list) else [])
                     if isinstance(b, dict) and b.get("type") == "tool_use"]
            msg = {"role": "assistant", "content": text_of(c) if c else ""}
            if calls:
                msg["tool_calls"] = calls
            if msg["content"] or calls:
                history.append(msg)
        if len(requests) >= max_requests:
            break
    # A request must end on a user or tool turn, as a real one does.
    keep = [i for i, r in enumerate(requests) if r and r[-1]["role"] in ("user", "tool")]
    return [requests[i] for i in keep], [actions[i] for i in keep]


_KEY = re.compile(r"[A-Za-z_./\\-][A-Za-z0-9_./\\-]{5,}")


def needed_from_history(action: str, history: list[dict], common: int = 30) -> set[str]:
    """What the agent's next action took from earlier tool output or the
    user: identifiers, paths and strings of six or more characters that it
    used and that are in the history. Tokens that occur `common` times or
    more are too ordinary to be information (JSON keys, "command").

    This is the ground truth for what the agent needed next, because it is
    what the agent actually did next.
    """
    source = "\n".join(m["content"] for m in history
                       if m["role"] in ("tool", "user") and isinstance(m.get("content"), str))
    return {t for t in _KEY.findall(action)
            if 0 < source.count(t) < common}


def present(token: str, text: str) -> bool:
    """Is `token` recoverable from `text`?

    Verbatim, or for a path, written the compact way a directory listing
    writes it: the directory on a line and the file name after it on the same
    line. Requiring the full string would count a readable listing as a loss.
    """
    if token in text:
        return True
    directory, slash, name = token.rpartition("/")
    if not slash or not name:
        return False
    marker = directory + "/"
    for line in text.splitlines():
        at = line.find(marker)
        if at != -1 and name in line[at + len(marker):]:
            return True
    return False


def retention(requests, actions, sent: list[str]) -> tuple[int, int, list[str]]:
    """(needed, still present, examples of what was lost) over a replay."""
    needed = kept = 0
    lost: list[str] = []
    for req, action, text in zip(requests, actions, sent, strict=True):
        for tok in needed_from_history(action, req):
            needed += 1
            if present(tok, text):
                kept += 1
            elif len(lost) < 12:
                lost.append(tok)
    return needed, kept, lost


def _direct_trace(requests, model, cache_history: bool) -> list[dict]:
    from tokenmizer.providers.providers import (
        _cache_minimum,
        _mark_history_cacheable,
        conversation_messages,
    )
    from tokenmizer.providers.tools import anthropic_messages

    cache = _PromptCache(_cache_minimum(model))
    bills = []
    for req in requests:
        conv = anthropic_messages(conversation_messages(req))
        bills.append(cache.bill(None, _mark_history_cacheable(conv) if cache_history else conv))
    return bills


def _proxy_trace(requests, model, max_tail=None) -> tuple[list[dict], int]:
    os.environ["TOKENMIZER_GRAPH_CHECKPOINT__STORAGE_DIR"] = tempfile.mkdtemp()
    import anthropic
    from fastapi.testclient import TestClient

    from tokenmizer.api import app as A
    from tokenmizer.providers.providers import AnthropicProvider, _cache_minimum

    ledger: list[dict] = []
    anthropic.AsyncAnthropic = _fake_anthropic(_PromptCache(_cache_minimum(model)), ledger)
    A._get_provider = lambda: AnthropicProvider(api_key="benchmark", model=model)

    async def _unlimited(request):
        return None

    A._check_rate_limit = _unlimited
    A.settings.provider = "anthropic"
    A.settings.cache.enabled = False
    A.settings.api_key = ""
    A.settings.graph_checkpoint.storage_dir = tempfile.mkdtemp()
    A._graph_cache.clear()
    if max_tail is not None:
        A._smart_window.max_tail_tokens = max_tail
    A._smart_window._frozen.clear()
    A._smart_window._held.clear()
    A._smart_window._fast.clear()

    with TestClient(A.app) as c:
        for req in requests:
            r = c.post("/v1/chat/completions",
                       json={"model": model, "messages": req, "session_id": "trace"})
            if r.status_code != 200:
                raise SystemExit(f"proxy returned {r.status_code}: {r.text[:300]}")
        nodes = len(A._graph_cache["trace"]._nodes) if "trace" in A._graph_cache else 0
    if len(ledger) != len(requests):
        raise SystemExit(f"{len(ledger)} provider calls for {len(requests)} requests")
    return ledger, nodes


def _direct(turns, model, cache_history: bool) -> list[dict]:
    """The client alone: every request is its own full history."""
    from tokenmizer.providers.providers import _cache_minimum, _mark_history_cacheable

    cache = _PromptCache(_cache_minimum(model))
    history, bills = [], []
    for user, assistant in _conversation(turns):
        history.append({"role": "user", "content": user})
        sent = _mark_history_cacheable(history) if cache_history else history
        bills.append(cache.bill(None, sent))
        history.append({"role": "assistant", "content": assistant})
    return bills


def _through_proxy(turns, model) -> tuple[list[dict], int]:
    os.environ["TOKENMIZER_GRAPH_CHECKPOINT__STORAGE_DIR"] = tempfile.mkdtemp()
    import anthropic
    from fastapi.testclient import TestClient

    from tokenmizer.api import app as A
    from tokenmizer.providers.providers import AnthropicProvider, _cache_minimum

    ledger: list[dict] = []
    anthropic.AsyncAnthropic = _fake_anthropic(_PromptCache(_cache_minimum(model)), ledger)
    provider = AnthropicProvider(api_key="benchmark", model=model)
    A._get_provider = lambda: provider

    async def _unlimited(request):
        return None

    A._check_rate_limit = _unlimited
    A.settings.provider = "anthropic"
    A.settings.cache.enabled = False
    A.settings.api_key = ""
    # A fresh directory per run. A reused one carries the previous run's
    # processed-message hashes, extraction early-returns, and the numbers
    # measure deduplication instead of the proxy.
    A.settings.graph_checkpoint.storage_dir = tempfile.mkdtemp()
    A._graph_cache.clear()

    session = f"savings-{turns}"
    history: list[dict] = []
    with TestClient(A.app) as c:
        for user, assistant in _conversation(turns):
            history.append({"role": "user", "content": user})
            r = c.post("/v1/chat/completions",
                       json={"model": model, "messages": history,
                             "session_id": session})
            if r.status_code != 200:
                raise SystemExit(f"proxy returned {r.status_code}: {r.text[:300]}")
            history.append({"role": "assistant", "content": assistant})
        nodes = len(A._graph_cache[session]._nodes) if session in A._graph_cache else 0
    if len(ledger) != turns:
        raise SystemExit(f"{len(ledger)} provider calls for {turns} turns")
    return ledger, nodes


def _report_trace(args) -> None:
    from tokenmizer.providers.providers import _cache_minimum

    print(f"model {args.model} · cache minimum {_cache_minimum(args.model)} tokens · "
          f"trace {Path(args.trace).name}")
    print("cost is in input-token units: full price 1, cache read "
          f"{READ}, cache write {WRITE}. Input only.\n")
    print(f"{'requests':>8} {'history':>9} | {'direct':>11} {'direct+cache':>13}"
          f" {'tokenmizer':>11} | {'vs direct':>9} {'vs +cache':>9} | tokens sent"
          f" {'direct':>9} {'tokenmizer':>11}")
    for n in args.requests:
        reqs, actions = load_trace_with_actions(args.trace, n)
        if not reqs:
            raise SystemExit("no usable requests in that trace")
        plain = _direct_trace(reqs, args.model, False)
        cached = _direct_trace(reqs, args.model, True)
        a, b = (sum(map(_cost, x)) for x in (plain, cached))
        tp = sum(x["total"] for x in plain)
        for tail in args.max_tail:
            proxied, nodes = _proxy_trace(reqs, args.model, tail)
            if nodes == 0:
                raise SystemExit("the graph is empty: extraction did not run")
            c = sum(map(_cost, proxied))
            tx = sum(x["total"] for x in proxied)
            label = "default" if tail is None else f"tail<={tail:,}"
            if args.retention:
                needed, kept, lost = retention(reqs, actions, [b["sent"] for b in proxied])
                label += (f"  | kept {kept:,}/{needed:,} "
                          f"({100 * kept / max(needed, 1):.1f}%) of what the agent used next")
                if lost:
                    print(f"{'':>8} lost e.g. {lost[:6]}")
            print(f"{len(reqs):>8} {plain[-1]['total']:>9,} | {a:>11,.0f} {b:>13,.0f} {c:>11,.0f} |"
                  f" {100 * (a - c) / a:>8.1f}% {100 * (b - c) / b:>8.1f}% |"
                  f" {'':>11}{tp:>9,} {tx:>11,}  {label}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="claude-sonnet-5")
    ap.add_argument("--turns", type=int, nargs="+", default=[10, 40, 150, 300])
    ap.add_argument("--trace", help="a Claude Code session transcript (.jsonl) to "
                    "replay instead of the bundled conversation")
    ap.add_argument("--requests", type=int, nargs="+", default=[20, 60, 150],
                    help="with --trace: how many requests of it to replay")
    ap.add_argument("--max-tail", type=int, nargs="+", default=[None],
                    help="with --trace: memory.max_tail_tokens values to compare")
    ap.add_argument("--retention", action="store_true",
                    help="with --trace: also report how much of what the agent "
                         "went on to use survived in what the proxy sent")
    args = ap.parse_args()

    import logging
    logging.disable(logging.WARNING)
    from tokenmizer.providers.providers import _cache_minimum
    try:
        import tiktoken
        tiktoken.get_encoding("cl100k_base")
        tokenizer = "tiktoken"
    except Exception:
        tokenizer = "CHARACTER ESTIMATE (no tokenizer could load)"

    if args.trace:
        _report_trace(args)
        return
    print(f"model {args.model} · cache minimum {_cache_minimum(args.model)} tokens"
          f" · tokenizer: {tokenizer}")
    print("cost is in input-token units: full price 1, cache read "
          f"{READ}, cache write {WRITE}. Input only — see the module docstring.\n")
    print(f"{'turns':>6} {'history':>8} | {'direct':>10} {'direct+cache':>13}"
          f" {'tokenmizer':>11} | {'vs direct':>9} {'vs +cache':>9} | nodes")
    for n in args.turns:
        plain = _direct(n, args.model, cache_history=False)
        cached = _direct(n, args.model, cache_history=True)
        proxied, nodes = _through_proxy(n, args.model)
        if nodes == 0:
            raise SystemExit("the graph is empty: extraction did not run, so "
                             "this would measure an empty proxy")
        a, b, c = (sum(map(_cost, x)) for x in (plain, cached, proxied))
        print(f"{n:>6} {plain[-1]['total']:>8} | {a:>10.0f} {b:>13.0f} {c:>11.0f} |"
              f" {100 * (a - c) / a:>8.1f}% {100 * (b - c) / b:>8.1f}% | {nodes}")


if __name__ == "__main__":
    main()
