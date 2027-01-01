"""TokenMizer configuration — Pydantic Settings with env var support."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# ── Nested sub-configs ────────────────────────────────────────────────────────
#
# These are plain pydantic.BaseModel, NOT BaseSettings. A BaseSettings
# subclass without its own env_prefix reads BARE environment variables —
# TerseOutputSettings() would pick up a plain `LEVEL` or `ENABLED` from
# the host process, so a stray ENABLED=false could silently disable
# compression, memory and terse output at once. They are nested value
# objects: the outer Settings already exposes every field via
# TOKENMIZER_-prefixed, __-nested vars (TOKENMIZER_TERSE_OUTPUT__LEVEL).


class CompressionSettings(BaseModel):
    enabled: bool = True
    engine: Literal["llmlingua2", "heuristic", "none"] = "heuristic"
    ratio: float = Field(default=0.5, ge=0.1, le=1.0)
    min_tokens_to_compress: int = Field(default=300, ge=0)


class MemorySettings(BaseModel):
    enabled: bool = True
    max_tokens_before_summary: int = Field(default=4000, ge=0)
    recent_turns_verbatim: int = Field(default=10, ge=0)
    # Hold the windowing cut still between cuts instead of sliding it one
    # turn per request, so the provider's prompt cache can serve the
    # history. Sends more tokens (the verbatim tail grows back to the
    # budget before the next cut) that are billed at the cache-read price,
    # which is a saving only where the provider caches prefixes.
    #   auto — on for anthropic, the provider this is measured against
    #   on / off — force it
    stable_window: Literal["auto", "on", "off"] = "auto"
    # Ceiling, in tokens, on the verbatim tail that windowing keeps.
    # recent_turns_verbatim counts messages, and in an agent loop one
    # message is a file or a test log. Whole steps are dropped from the
    # front of the tail until it fits; the newest step never is. 0 = no
    # ceiling, the tail is exactly recent_turns_verbatim messages.
    #
    # 16,000 is roughly the last two or three steps of an agent loop whose
    # tools return files and logs, which is also what Anthropic's own
    # context-editing keeps by default (the last three tool uses). It only
    # ever bites once a tail is that big, so a chat session never sees it.
    # What it costs is that a file read four steps ago is no longer in the
    # request and has to be read again; that trade is measured on token
    # cost (docs/benchmarks.md) and NOT on answer quality, which needs a
    # real model. Set 0 to keep every recent message verbatim.
    max_tail_tokens: int = Field(default=16000, ge=0)
    # Budget, in tokens, for an index of the file paths that appeared in the
    # tool output windowing drops, kept in the resume block. Measured on a
    # real agent session: without it 71% of what the agent went on to use
    # was still in the request, with it 94%. The dropped output is gone, but
    # the agent still knows which files exist and where, and what to read
    # again. The index goes in the frozen bridge, so it is billed once per
    # cut and read from the provider's cache after. 0 leaves it out.
    tool_index_tokens: int = Field(default=1500, ge=0)
    # Keep the turns windowing drops, verbatim, in storage_dir.
    #
    # The graph remembers what the extractor has a node type for. A figure,
    # a snippet, an exact error string or a constraint stated in passing has
    # none, and before this it left the session permanently at the first
    # cut. Archived turns are already redacted, are searched by keyword on
    # each later turn, and the best match is quoted back when the question
    # is clearly about it — so a windowed session can still answer "what
    # was the exact timeout we set?". Deleted with the session.
    archive_dropped_turns: bool = True
    # Ceiling, in tokens, on the verbatim excerpt quoted back from the
    # archive on a turn that asks about it. 0 archives without recalling.
    recall_excerpt_tokens: int = Field(default=300, ge=0)


class GraphCheckpointSettings(BaseModel):
    enabled: bool = True
    trigger_at_percent: float = Field(default=0.85, ge=0.5, le=0.99)
    storage_dir: str = "./checkpoints"
    max_resume_tokens: int = Field(default=400, ge=1)
    # True = a background extraction call runs each turn. With
    # extraction_provider empty it goes to the SAME provider and model you
    # chat with, so its cost is comparable to a chat turn's input, not a
    # cheap-model fraction of it.
    use_llm_extraction: bool = False
    # Where LLM extraction runs, separately from chat. Empty = the chat
    # provider. "ollama" runs it on a local model: nothing the session says
    # leaves the machine for extraction, and it costs nothing per call, while
    # chat can stay on whichever provider answers best. Any other provider
    # name uses that provider's key.
    extraction_provider: Literal["", "anthropic", "claude", "openai", "gpt", "deepseek",
                                 "mistral", "grok", "cohere", "gemini", "ollama",
                                 "openrouter"] = ""
    # The extraction model. Empty = the chat model on the same provider.
    # With extraction_provider: ollama, "auto" (or empty) picks the best
    # installed model — see providers/ollama_models.py, and rank what you
    # have with `python -m benchmarks.extraction_models`.
    extraction_model: str = ""
    # Seconds one extraction call may take. Separate from request_timeout
    # because a local model on a CPU is slow and extraction runs in the
    # background, where waiting costs no one a response.
    extraction_timeout: float = Field(default=300.0, gt=0)
    # Output-token budget for the LLM extraction call. A model that reasons
    # before it answers spends part of this on reasoning, so a budget sized
    # for the JSON alone can be exhausted before the JSON is complete; raise
    # it if the log reports a truncated extraction reply.
    extraction_max_tokens: int = Field(default=2048, ge=256, le=16384)
    # Validation score a candidate node needs to be written to the graph
    # (graph_memory/validator.py). Higher keeps fewer, surer nodes.
    min_confidence: float = Field(default=0.65, ge=0.0, le=1.0)
    # Node cap per session. Over it, pruning moves the least important
    # resolved nodes to cold storage (graph_pruned) — kept, searchable and
    # restorable, just no longer ranked. Active decisions, open errors,
    # work in progress, goals and schemas are never moved, whatever the
    # count. Was a hard-coded 200, sized for a storage layout that rewrote
    # the whole graph on every turn; per-row storage made that cost
    # irrelevant.
    max_nodes: int = Field(default=500, ge=50)
    # Blend embedding similarity into GraphMemory.query(), the ranker that
    # decides which nodes get injected into the prompt each turn.
    #
    # Default off, and the reason is the size of the evidence, not doubt
    # about the direction.
    #
    # The pair once quoted here — recall@6 85% keyword vs 92% with
    # embeddings — came from a 13-case eval, where one question flipping
    # moves the headline by 8 points. That eval is now 40 cases and
    # keyword ranking scores 95% on it; the 92% figure has NOT been
    # re-measured against it and must not be quoted (docs/roadmap.md and
    # README.md say the same, and this comment used to contradict them).
    #
    # Re-measuring needs the model, which needs huggingface.co, so it is
    # `python -m benchmarks.graph_retrieval.query_eval --semantic` on a
    # host with egress. Until someone runs that, the honest statement is
    # that the direction is expected and the size is unknown — and
    # turning this on puts a model forward pass on the request path.
    #
    # Requires sentence-transformers, which ships in the `cache` extra
    # (pip install "tokenmizer[cache]") — the same model semantic_cache,
    # reasoning.py and decision_tracker.py already share, so enabling this
    # adds no new dependency and no second model in memory.
    # Without it this silently stays off rather than failing.
    #
    #   "auto" (the default) — on when the model is actually loadable, off
    #                          otherwise. Measured on the retrieval eval:
    #                          keyword ranking gets recall@6 95% over 40
    #                          paraphrased questions, and the misses are
    #                          exactly the paraphrases embeddings exist
    #                          for. A capability that is present should not
    #                          need a second switch to be used.
    #   true / false        — force it, for a deployment that wants the
    #                          behaviour pinned either way.
    #
    # "auto" resolves ONCE, at startup, by trying to load the model — not
    # per request, and never by assuming the package being installed means
    # the weights are present. sentence-transformers ships no weights, so
    # "installed" and "loadable" are different questions on an air-gapped
    # host or behind an egress proxy.
    semantic_retrieval: bool | Literal["auto"] = "auto"
    # Rank a principal's OTHER sessions' nodes alongside the current
    # session's when building retrieval results (Memory.search() and the
    # proxy's context-injection step) — see graph_memory/cross_session.py.
    # A principal is the same identity security/ownership.py already binds
    # sessions to, so this reuses that boundary rather than adding a new
    # one: retrieval never crosses between two different API keys.
    #
    # Default off, same reasoning as semantic_retrieval above: mixing in
    # another session's nodes changes what the recall/decision/error
    # fixtures in benchmarks.eval see, so it stays off until measured on a
    # real multi-session corpus rather than assumed safe because the logic
    # looks right. Enabling it costs one extra SQLite read per other
    # session pulled in (bounded — see cross_session.MAX_OTHER_SESSIONS).
    cross_session_recall: bool = False


class RoutingSettings(BaseModel):
    """DEPRECATED — scheduled for removal one release after this one.

    Complexity-based model routing was advertised as a pipeline layer, but
    there has never been an implementation: nothing has ever read
    `enabled`, `simple_model`, `medium_model`, `complex_model` or
    `complexity_threshold`, and `savings["routing"]` was a hardcoded 0.

    What people actually asked this block for is "send model X to model Y",
    which is now `model_map` at the top level and is implemented. Scoring a
    prompt's complexity well enough to pick a model for someone is a
    research problem, and shipping a switch that silently does nothing is
    worse than not shipping it.

    The fields are kept only so an existing tokenmizer.yaml carrying a
    `routing:` block still loads — Settings uses extra="forbid", so
    deleting them would turn every such config into a hard startup
    failure. get_settings() warns whenever the block is present at all,
    not just when it is enabled, because a `routing:` block in a config
    file is a belief about behaviour either way.
    """
    enabled: bool = False
    simple_model: str = "claude-haiku-4-5"
    medium_model: str = "claude-sonnet-4-6"
    complex_model: str = "claude-sonnet-4-6"
    complexity_threshold: float = Field(default=0.6, ge=0.0, le=1.0)


class CacheSettings(BaseModel):
    enabled: bool = True
    # Below ~0.9 a merely related prompt is answered with another prompt's
    # cached reply, so the floor keeps it a near-duplicate test. Unbounded,
    # -1 matched everything and 1.5 silently disabled the layer.
    similarity_threshold: float = Field(default=0.92, ge=0.5, le=1.0)
    ttl_seconds: int = Field(default=3600, ge=1)
    # 0 made the first write spin forever in the eviction loop.
    max_size: int = Field(default=10_000, ge=1)
    # A cap on ENTRIES is not a cap on memory. An entry holds a full LLM
    # response, and 10,000 of those at 60 KB each is 600 MB resident with
    # nothing in the process to stop it — the operator sees
    # "utilization_pct: 100" and no indication that it means a gigabyte.
    # Both bounds are enforced; whichever binds first wins.
    max_bytes: int = Field(default=256 * 1024 * 1024, ge=1024)
    # One pathological response must not be able to spend the whole
    # budget. Above this an answer is served but not remembered.
    max_entry_bytes: int = Field(default=1024 * 1024, ge=1)
    # The semantic layer is an O(n) Python loop over the cache on every
    # MISS, which is the request path. Scanning the most recent N is a
    # bound on the worst case; the entries it skips are the coldest ones,
    # which are also the least likely to match.
    max_semantic_scan: int = Field(default=2_000, ge=0)
    # "session" (default): every cached prompt is scoped to its session_id,
    # never shared across sessions — safe by default for hosted/team use.
    # "shared": non-sensitive prompts are shared globally across sessions
    # (higher hit rate, but requires trusting the sensitivity heuristic in
    # semantic_cache/cache.py::_is_session_sensitive). Opt in
    # explicitly; do not flip this without understanding that heuristic's
    # documented limits.
    share_scope: Literal["session", "shared"] = "session"


class PreferenceSettings(BaseModel):
    """Habits that outlive a session — "keep it brief", "always
    TypeScript" — remembered per principal and injected into the system
    prompt. See tokenmizer/preferences.py.

    OFF by default, deliberately. The failure mode of a preference memory
    is not forgetting: it is remembering something that was never a
    preference and repeating it in every prompt you send for the rest of
    the year. The detector is a set of regexes, it will have false
    positives, and an operator should turn this on knowing that. `/api/
    preferences` lists what was remembered and deletes any of it.
    """
    enabled: bool = False
    # How many lines, and how much prompt they may take. The cost of the
    # feature is exactly this.
    max_items: int = Field(default=4, ge=0)
    max_chars: int = Field(default=400, ge=0)


class TerseOutputSettings(BaseModel):
    enabled: bool = True
    level: Literal["lite", "full", "ultra"] = "full"
    # What the injected instruction asks for.
    #   terse    — shorter answers: no preamble, no closing, fragments allowed.
    #   minimal  — shorter answers AND smaller changes: reuse what exists
    #              before writing, stdlib before a dependency, the shortest
    #              diff that works, no scaffolding for later. For coding
    #              sessions this is where most of the tokens go — not in the
    #              prose around a change, in the change itself.
    # One field with one value, deliberately: two brevity prompts fight each
    # other, which docs/comparisons.md already warns about for running any
    # other brevity prompt alongside this layer.
    style: Literal["terse", "minimal"] = "terse"
    # Leave the instruction out of requests whose output limit is below
    # this. It costs its own length in input on every request and can only
    # save output; a reply capped at a few hundred tokens has little to
    # save, so on short exchanges it was a net cost.
    min_max_tokens: int = Field(default=512, ge=0)
    # ...and out of conversations shorter than this many tokens. Measured on
    # a six-turn chat, the instruction was the proxy's ENTIRE overhead: +22%
    # input with it, +0% without. Its saving is in output, which no local
    # measurement can see, so on a conversation this small it is left out
    # and the request goes upstream exactly as the client sent it. Past
    # this size it is a few percent of the request. 0 = always add it.
    min_conversation_tokens: int = Field(default=1500, ge=0)
    # ...and out of every request until windowing first trims the session's
    # history. Before that cut the proxy saves nothing on input, so the
    # instruction was pure overhead: +2.5% at 40 turns against a client
    # caching its own history. From the cut on, windowing saves far more
    # than the instruction's ~26 tokens, so a session never costs more
    # input than going direct. A request windowing cannot apply to (no
    # session id, memory off) never gets it. False = the size threshold
    # alone decides, as before.
    wait_for_windowing: bool = True


class PrivacySettings(BaseModel):
    # Nothing leaves this machine except to hosts named here. Refuses to
    # start with a remote provider, and blocks every other connection and
    # DNS lookup in the process. See tokenmizer/core/privacy.py.
    local_only: bool = False
    # Hosts a local_only process may still reach: your own gateway or
    # inference server. Loopback is always allowed. An HTTP proxy must be
    # listed to be reachable, and then so is everything behind it.
    allowed_hosts: list[str] = Field(default_factory=list)


class SecuritySettings(BaseModel):
    """What the proxy changes or refuses on the way in.

    Each of these edits or blocks a request the caller believes went out
    as written, so each has to be something an operator can see and turn
    off. Until these existed, redaction and the injection filter were
    unconditional.
    """
    # Replace recognisable credentials with [REDACTED] before a message
    # reaches the provider, the graph or a checkpoint.
    redact_secrets: bool = True
    # Email addresses. On by default as it always was; turn it off when the
    # addresses ARE the work (a mail merge, a contacts migration).
    redact_emails: bool = True
    # Card numbers (Luhn-checked) and US SSNs. Off by default: a digit run
    # that passes a checksum is not always a card.
    redact_pii: bool = False
    # The keyword denylist in security/middleware.py.
    #   block — refuse the request with a 400 (the previous behaviour)
    #   log   — let it through and log the match
    #   off   — do not scan
    # It is a speed bump against copy-pasted jailbreaks, not a boundary;
    # see that module's docstring before relying on it.
    injection_filter: Literal["block", "log", "off"] = "block"
    # Hosts this server answers to, by Host header. Empty (the default):
    # localhost only when no api_key is set — which blocks DNS-rebinding
    # pages from reading memory through the visitor's browser — and any
    # host once a key is required. List the names you reach it by
    # (e.g. "tokenmizer.internal") to serve them without a key; "*" allows all.
    trusted_hosts: list[str] = Field(default_factory=list)
    # Largest request body accepted, in bytes. 32 MiB covers an agent turn
    # carrying large tool output; beyond it a request is a 413, not a
    # memory spike.
    max_request_bytes: int = Field(default=32 * 1024 * 1024, ge=1024)


class RetentionSettings(BaseModel):
    """How long a session nobody has touched is kept.

    0 keeps everything forever, which is what happened before there was a
    setting: no session was ever deleted, by anything. `DELETE
    /api/session/{id}` removes one on request whatever this is set to.
    """
    session_ttl_days: float = Field(default=0, ge=0)


class FileIntelligenceSettings(BaseModel):
    """Layer 0: large pasted files in OLDER turns are replaced by a digest.

    The turn being asked about is never digested — the question is about
    exactly that content.
    """
    enabled: bool = True
    token_budget_per_file: int = Field(default=600, ge=50)
    # Also digest the turn being asked (e.g. a pasted 5 MB CSV). Off: a
    # digest is a sample, and a question about the exact content — "which
    # line is wrong", "sum this column" — cannot be answered from one.
    digest_current_turn: bool = False


class RateLimitSettings(BaseModel):
    """Per-client request budget. These were constants in api/app.py."""
    enabled: bool = True
    # Per client address, and on localhost the agent, the dashboard and the
    # MCP server all share one address. At 60/min (burst 10) a busy agent
    # loop or parallel sub-agents got 429 from the proxy mid-task; 10/s
    # still stops a runaway loop from draining the provider budget.
    requests_per_minute: int = Field(default=600, ge=1)
    burst: int = Field(default=100, ge=0)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="TOKENMIZER_",
        env_nested_delimiter="__",
        env_file=".env",
        # "forbid", not "ignore": a misspelled key would otherwise parse
        # cleanly and discard the value with no exception and no log line.
        # Forbidding raises the same way a YAML syntax error does, so a
        # typo hits the same fail-closed path in get_settings() below.
        extra="forbid",
    )

    # Provider — synced exactly with providers/registry.py
    provider: Literal[
        "anthropic", "claude",
        "openai", "gpt",
        "deepseek",
        "mistral",
        "grok",
        "cohere",
        "gemini",
        "ollama",
        "openrouter",
    ] = "anthropic"

    default_model: str = "claude-sonnet-4-6"

    # TOKENMIZER_ENV and TOKENMIZER_CONFIG, declared so that writing them
    # in a .env file works. They were read straight from os.environ and
    # were not fields, so with extra="forbid" a `.env` line saying
    # TOKENMIZER_ENV=production — the natural place for it — was an
    # "extra input" that crashed startup. `env` is honoured from either
    # source (see get_settings); `config` only from the real environment,
    # because the file it names has to be found before .env is read.
    env: str = ""
    config: str = ""

    # Client model alias -> the model actually sent to the provider. This
    # is what the never-implemented `routing` block was reached for: a
    # client hard-codes "gpt-4" or an agent framework pins a name you do
    # not run, and you want one place to redirect it without touching the
    # client. Exact match on the requested name, applied once (the result
    # is not re-mapped, so a map cannot loop), and reported back in
    # `tokenmizer.model_mapped_from` so a surprising answer is traceable
    # to the substitution rather than to the model.
    model_map: dict[str, str] = Field(default_factory=dict)

    # Which domain pack the extractor runs. "coding" (the default) adds
    # nothing to the patterns that have always run, so changing this can
    # only add recall on sessions the coding phrasings do not cover — a
    # research log, an incident review, a product discussion. See
    # graph_memory/domains.py, and docs/benchmarks.md for each pack's
    # own measured numbers.
    domain: Literal["coding", "research", "ops", "product"] = "coding"

    # API keys (prefer env vars over config file)
    anthropic_api_key: str = ""
    openai_api_key: str = ""
    gemini_api_key: str = ""
    grok_api_key: str = ""
    deepseek_api_key: str = ""
    mistral_api_key: str = ""
    cohere_api_key: str = ""
    openrouter_api_key: str = ""

    # Where the provider lives, when it is not the vendor's own endpoint.
    #
    # openai_base_url points the `openai` provider at anything that speaks
    # its API: Azure OpenAI, LiteLLM, vLLM, LM Studio, a corporate gateway.
    # ollama_base_url matters the moment the proxy runs in a container,
    # where "localhost" is the container and not the machine Ollama is on
    # (use http://host.docker.internal:11434 there). Empty keeps each
    # adapter's default.
    openai_base_url: str = ""
    ollama_base_url: str = ""
    # Context window, in tokens, requested from Ollama for every call, chat
    # and extraction. Ollama's default is small (2,048 or 4,096 depending on
    # the version) and a longer prompt loses its START silently — the system
    # prompt and the oldest turns. 0 keeps Ollama's default.
    ollama_num_ctx: int = Field(default=8192, ge=0)

    # Where the state that is NOT the graph lives — today, the rate
    # limiter's token buckets.
    #
    #   memory  one process, nothing shared. The default, and correct for
    #           a single-worker deployment: it costs nothing per request.
    #   sqlite  shared by every worker on this host, in storage_dir. Use
    #           it with `--workers N`, where "memory" enforces the
    #           configured limit once PER WORKER — 60/min across four
    #           workers is 240/min, and a limit that is not the limit is
    #           worse than none because it is written down.
    #   redis   accepted so old configs load; NEVER IMPLEMENTED. Nothing
    #           has ever read it. Use "sqlite", which is implemented and
    #           covers the same deployment.
    #
    # Neither option spans hosts: several machines behind a load balancer
    # need the limit at the load balancer.
    state_backend: Literal["memory", "sqlite", "redis"] = "memory"
    redis_url: str = "redis://localhost:6379/0"

    # Auth
    api_key: str = ""  # TOKENMIZER_API_KEY — empty = dev mode (no auth)
    # Additional accepted credentials. Each one is a SEPARATE principal
    # for session-ownership purposes, so different callers get genuinely
    # isolated sessions (see security/ownership.py). With this empty, the
    # deployment is single-tenant: every caller shares one principal and
    # therefore one session namespace — which is the honest description
    # of what a single shared api_key has always meant.
    api_keys: list[str] = []
    # Optional stable names for keys: {"<key>": "team-a"}. A session belongs
    # to the principal that created it, and the principal was a hash of the
    # key, so rotating a key orphaned every session made with it. A named
    # key's principal is its name: give the new key the old key's name and
    # its sessions follow. At startup, sessions owned by a named key's hash
    # are moved to the name, so naming an existing key keeps its sessions.
    api_key_names: dict[str, str] = Field(default_factory=dict)
    # Price per 1K tokens, (input, output) in USD, for the cost estimates in
    # /api/stats. Matched as a substring of the MODEL name, longest first,
    # then of the provider name. Built-in figures are rough defaults per
    # provider and are labelled as estimates; put your contract prices here.
    pricing: dict[str, list[float]] = Field(default_factory=dict)

    # CORS
    cors_origins: list[str] = ["http://localhost:3000", "http://localhost:8000"]

    # Rate limiting: trust X-Forwarded-For?
    #
    # Rate limits key on request.client.host, which behind a load
    # balancer, ingress, or CDN is the PROXY's address — so every client
    # in the world shares one 60/min bucket and one noisy tenant starves
    # everyone. The fix is to read the forwarded client address, but
    # X-Forwarded-For is caller-supplied and trivially spoofed, so
    # trusting it unconditionally would hand every client an unlimited
    # supply of fresh buckets. It must therefore be opt-in, and only
    # enabled when a proxy you control actually overwrites the header.
    trust_proxy_headers: bool = False
    # How many right-hand entries of X-Forwarded-For are your own proxies.
    # With one load balancer this is 1: the last entry is what your LB
    # appended, and the entry before it is the real client.
    trusted_proxy_hops: int = Field(default=1, ge=0)

    # Sub-configs
    compression: CompressionSettings = Field(default_factory=CompressionSettings)
    memory: MemorySettings = Field(default_factory=MemorySettings)
    graph_checkpoint: GraphCheckpointSettings = Field(default_factory=GraphCheckpointSettings)
    # Deprecated; see RoutingSettings. Kept so old configs still load.
    routing: RoutingSettings = Field(default_factory=RoutingSettings)
    cache: CacheSettings = Field(default_factory=CacheSettings)
    preferences: PreferenceSettings = Field(default_factory=PreferenceSettings)
    terse_output: TerseOutputSettings = Field(default_factory=TerseOutputSettings)
    privacy: PrivacySettings = Field(default_factory=PrivacySettings)
    security: SecuritySettings = Field(default_factory=SecuritySettings)
    file_intelligence: FileIntelligenceSettings = Field(default_factory=FileIntelligenceSettings)
    rate_limit: RateLimitSettings = Field(default_factory=RateLimitSettings)
    retention: RetentionSettings = Field(default_factory=RetentionSettings)

    # How long an upstream provider call may hang before it is
    # abandoned. Every vendor SDK used by providers/providers.py
    # defaults to 600 seconds; on a proxy that is not a timeout, it is
    # an outage — a hung upstream holds the request, the session lock,
    # the extraction slot and the session's place in the graph cache for
    # ten minutes, and a handful of them is the whole worker. 120s
    # matches what the Ollama adapter already used before this was a
    # setting. 0 or less restores each SDK's own default, for anyone who
    # genuinely wants to wait.
    request_timeout: float = Field(default=120.0, gt=0)

    # Server
    # Was "0.0.0.0" (all interfaces) — the CLI's `serve` command didn't
    # even read this field until this fix (see cli.py), so the old
    # default was inert. Now that it's wired in, localhost-only is the
    # safe default; the documented Docker deployment path is unaffected
    # since the Dockerfile always passes --host 0.0.0.0 explicitly.
    proxy_host: str = "127.0.0.1"
    proxy_port: int = Field(default=8000, ge=1, le=65535)

    def get_api_key_for_provider(self, provider: str) -> str:
        mapping = {
            "anthropic": self.anthropic_api_key,
            "claude": self.anthropic_api_key,
            "openai": self.openai_api_key,
            "gpt": self.openai_api_key,
            "gemini": self.gemini_api_key,
            "grok": self.grok_api_key,
            "deepseek": self.deepseek_api_key,
            "mistral": self.mistral_api_key,
            "cohere": self.cohere_api_key,
            "openrouter": self.openrouter_api_key,
            "ollama": "",
        }
        return mapping.get(provider, "")

    @classmethod
    def from_yaml(cls, path: str) -> Settings:
        """Load settings from YAML, with environment variables taking
        precedence over the file — the behaviour tokenmizer.yaml's own
        header has always promised ("Environment variables always
        override this file") and that docker-compose.yml depends on.

        The trap this avoids: in pydantic-settings, values passed to
        __init__ are the HIGHEST priority source — above env vars — so a
        plain `cls(**data)` makes the YAML win every conflict. Since the
        shipped tokenmizer.yaml is COPY'd into the Docker image and sets
        provider/state_backend/cors_origins, the matching TOKENMIZER_*
        variables would be inert.

        So: drop from the YAML payload any key the environment also sets,
        letting those fall through to the env source underneath.
        """
        import yaml
        with open(path) as f:
            data = yaml.safe_load(f) or {}
        if not isinstance(data, dict):
            raise TypeError(
                f"{path} must contain a YAML mapping at the top level, "
                f"got {type(data).__name__}"
            )
        return cls(**_strip_env_overridden(data))


_ENV_PREFIX = "TOKENMIZER_"
_ENV_NESTED_DELIM = "__"


def _environment_names() -> set:
    """Upper-cased names of every variable the env source will read: the
    process environment AND the `.env` file. pydantic-settings matches
    names case-insensitively and reads `.env` too, so checking only
    `os.environ` as typed let a `.env` value or a lower-case variable
    lose to the YAML file it is documented to override."""
    import os
    names = {k.upper() for k in os.environ}
    try:
        with open(".env", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.lower().startswith("export "):
                    line = line[7:].lstrip()
                if line and not line.startswith("#") and "=" in line:
                    names.add(line.split("=", 1)[0].strip().upper())
    except OSError:
        pass
    return names


def _strip_env_overridden(data: dict, _prefix: str = _ENV_PREFIX) -> dict:
    """Remove YAML keys that an environment variable also sets, so the env
    value wins. Mirrors the env_prefix / env_nested_delimiter scheme
    declared in Settings.model_config.

    `provider: anthropic` in YAML is dropped when TOKENMIZER_PROVIDER is
    set; `graph_checkpoint.trigger_at_percent` is dropped when either
    TOKENMIZER_GRAPH_CHECKPOINT (the whole object) or
    TOKENMIZER_GRAPH_CHECKPOINT__TRIGGER_AT_PERCENT (the one field) is
    set. Nested dicts are pruned per-key rather than wholesale, so
    setting one nested env var does not discard its YAML siblings.
    """
    out: dict = {}
    env_names = _environment_names()
    for key, value in data.items():
        env_name = f"{_prefix}{key}".upper()
        if env_name in env_names:
            continue  # env sets this outright — let the env source supply it
        if isinstance(value, dict):
            pruned = _strip_env_overridden(value, f"{env_name}{_ENV_NESTED_DELIM}")
            if pruned or not value:
                out[key] = pruned
            # if every sub-key was env-overridden, omit the parent entirely
            continue
        out[key] = value
    return out


class ConfigSecurityError(RuntimeError):
    """Raised when TOKENMIZER_ENV=production and the effective config is
    unsafe to boot with — either it failed to load at all, or it loaded
    fine but landed on permissive defaults (e.g. no api_key). Refusing to
    start is the point: a production deployment must never silently run
    more permissively than the operator configured."""


_settings: Settings | None = None


def _is_production() -> bool:
    """Read directly from the environment, not from a Settings field —
    this must be checkable BEFORE we know whether Settings() can even be
    constructed (a config load failure is exactly the case this guards
    against), so it can't depend on the object it's deciding how to
    handle. Matches the flag name issue #28 itself proposed."""
    import os
    return os.environ.get("TOKENMIZER_ENV", "").strip().lower() == "production"


def resolve_semantic_retrieval(value) -> bool:
    """Turn the `semantic_retrieval` setting into a yes or a no.

    "auto" means "on if the embedding model is actually loadable". That is
    a question only trying can answer — sentence-transformers ships no
    weights, so the package being installed says nothing about whether the
    model is there on an air-gapped host or behind an egress proxy. The
    engine caches the attempt per process, so this costs one try at
    startup, not one per request.
    """
    if value is True or value is False:
        return value
    try:
        from tokenmizer.semantic_cache.cache import EmbeddingEngine
        return bool(EmbeddingEngine.get().available)
    except Exception:
        return False


def _routing_block_present(yaml_path: str) -> bool:
    """Is a `routing:` block configured at all, by file or by environment?

    Deliberately not `settings.routing.enabled`: the point of the warning
    is that the block does nothing whatever its value, so an operator who
    wrote `routing: {enabled: false, simple_model: ...}` — and therefore
    believes the other four fields mean something — has to be told too.
    Never raises: a config that cannot be re-read is already reported by
    the loader above, and a warning is not worth a second failure.
    """
    import os

    if any(k.startswith("TOKENMIZER_ROUTING") for k in os.environ):
        return True
    if not os.path.exists(yaml_path):
        return False
    try:
        import yaml
        with open(yaml_path) as f:
            data = yaml.safe_load(f) or {}
        return isinstance(data, dict) and "routing" in data
    except Exception:
        return False


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        import logging
        import os
        logger = logging.getLogger(__name__)
        production = _is_production()
        yaml_path = os.environ.get("TOKENMIZER_CONFIG", "tokenmizer.yaml")

        if os.path.exists(yaml_path):
            try:
                loaded = Settings.from_yaml(yaml_path)
            except Exception as e:
                # A config that fails to load must never fall back
                # silently. The defaults are dev-mode permissive — no API
                # key required, in-memory state — so an operator whose
                # YAML has a typo would otherwise run with none of their
                # security settings applied and no indication why.
                # Logging at error makes it visible at startup; in
                # production, logging is not a safety control, so
                # TOKENMIZER_ENV=production refuses to start instead.
                if production:
                    logger.error(
                        f"Failed to load config from {yaml_path}: {e}. "
                        "TOKENMIZER_ENV=production — refusing to start "
                        "rather than fall back to permissive defaults."
                    )
                    raise ConfigSecurityError(
                        f"Refusing to start: TOKENMIZER_ENV=production and "
                        f"{yaml_path} failed to load ({type(e).__name__}: {e}). "
                        "Fix the config file, or explicitly unset "
                        "TOKENMIZER_ENV (or set it to a non-'production' "
                        "value) to accept dev-mode permissive defaults "
                        "instead."
                    ) from e
                logger.error(
                    f"Failed to load config from {yaml_path}: {e}. "
                    "Falling back to hardcoded defaults — this means any "
                    "settings in your YAML file (including api_key, "
                    "cors_origins, state_backend) are NOT applied. Fix the "
                    "YAML file and restart."
                )
                loaded = Settings()
        else:
            loaded = Settings()

        # Fail-closed floor: even when loading succeeded WITHOUT any
        # exception, a production deployment must never boot
        # unauthenticated. This covers the gap issue #28's literal ask
        # (parse-failure fallback) didn't: an operator who simply never
        # set api_key at all — no typo, no load error, just a genuine
        # config gap — would otherwise get a perfectly "successful" boot
        # into the same unauthenticated state.
        # TOKENMIZER_ENV=production written in .env rather than exported.
        production = production or loaded.env.strip().lower() == "production"

        if production and not (loaded.api_key or any(loaded.api_keys)):
            logger.error(
                "TOKENMIZER_ENV=production but no api_key is configured — "
                "refusing to start unauthenticated."
            )
            raise ConfigSecurityError(
                "Refusing to start: TOKENMIZER_ENV=production but no "
                "api_key is set (TOKENMIZER_API_KEY env var, or api_key in "
                "tokenmizer.yaml). Set an API key, or explicitly unset "
                "TOKENMIZER_ENV to run in development mode."
            )

        # Warn about settings that are accepted but not implemented, so a
        # config value can never quietly mean nothing. See
        # RoutingSettings' docstring. The warning fires on the block being
        # PRESENT, not on enabled, because a `routing:` block in a config
        # file is a belief about behaviour whichever way it is set.
        if loaded.state_backend == "redis":
            logger.warning(
                "state_backend: redis is accepted but NOT IMPLEMENTED — "
                "nothing has ever read it, so state is per-process as if "
                "it were \"memory\". Use \"sqlite\" for a shared store "
                "across workers on one host."
            )

        if _routing_block_present(yaml_path):
            logger.warning(
                "The `routing:` block is DEPRECATED and does nothing: "
                "complexity-based model routing was never implemented, and "
                "no request has ever been routed differently. It is still "
                "accepted so existing config files keep loading, and will "
                "be removed one release from now. To redirect a client's "
                "model name to another model, use `model_map`."
            )

        _settings = loaded
    return _settings
