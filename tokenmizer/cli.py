"""TokenMizer CLI"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel

# Force UTF-8 output streams: Windows consoles default to cp1252, which
# cannot encode the emoji in help/output text and would crash the CLI
# before printing anything.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8")
        except Exception:
            pass  # non-reconfigurable stream (e.g. pytest capture) — harmless

app = typer.Typer(
    name="tokenmizer",
    help="TokenMizer — Never lose your AI context again.",
    add_completion=False,
)
console = Console()


# ── Shared HTTP helpers for the stats/checkpoint/resume commands ────────────
#
# `checkpoint` and `resume` must never call httpx.post/httpx.get with NO
# error handling at all — unlike `stats`, which already wrapped its call and
# printed a clean "Cannot reach server" message. An unreachable server (the
# single most common real-world CLI failure mode) crashed both commands with
# a raw, unhandled traceback instead of a clean error and exit code. Both
# commands now go through the same two helpers `stats` already used the
# pattern for, so all three fail the same way.

def _report_unreachable(exc: Exception) -> None:
    """Explain an unreachable server in terms of what to do about it.

    "Cannot reach server: [Errno 111] Connection refused" is what the
    stack knows, not what the reader needs. By far the most common cause
    is that nothing is running yet — often on the reader's first command
    — and an errno does not say `tokenmizer serve`.
    """
    import httpx

    if isinstance(exc, httpx.ConnectError):
        console.print(
            "[red]TokenMizer is not running.[/red]\n"
            "Start it with [bold]tokenmizer serve[/bold], then run this again.\n"
            "[dim]If it is running elsewhere, pass --server http://host:port.[/dim]"
        )
    elif isinstance(exc, httpx.TimeoutException):
        console.print(
            "[red]TokenMizer did not respond in time.[/red]\n"
            "[dim]It may still be starting up, or busy with a long request.[/dim]"
        )
    else:
        console.print(f"[red]Cannot reach TokenMizer:[/red] {type(exc).__name__}: {exc}")


def _cli_get(url: str, headers: dict, timeout: float):
    import httpx
    try:
        return httpx.get(url, headers=headers, timeout=timeout)
    except httpx.HTTPError as e:
        _report_unreachable(e)
        raise typer.Exit(1) from e


def _cli_post(url: str, headers: dict, timeout: float):
    import httpx
    try:
        return httpx.post(url, headers=headers, timeout=timeout)
    except httpx.HTTPError as e:
        _report_unreachable(e)
        raise typer.Exit(1) from e


def _cli_delete(url: str, headers: dict, timeout: float):
    import httpx
    try:
        return httpx.delete(url, headers=headers, timeout=timeout)
    except httpx.HTTPError as e:
        _report_unreachable(e)
        raise typer.Exit(1) from None


def _resolve_session_id(session_id: str | None) -> str:
    """Use the id given, else derive one from the working directory.

    Nothing had a default, so the plugin skills instructed the assistant to
    ask for one in prose — which is why the same command greeted different
    people differently. The derived id is announced rather than applied
    silently: a default the reader cannot see is worse than a prompt.
    """
    if session_id:
        return session_id

    from tokenmizer.core.session import default_session_id

    derived = default_session_id()
    if derived is None:
        console.print(
            "[red]No session ID given, and this directory has no usable "
            "name to derive one from.[/red]\n"
            "[dim]Pass one explicitly, e.g. tokenmizer checkpoint my-project[/dim]"
        )
        raise typer.Exit(2)

    console.print(f"[dim]Session: {derived} (from the current directory)[/dim]")
    return derived


def _require_fields(data: dict, *fields: str) -> bool:
    """
    `checkpoint` and `resume` must not access response fields with
    direct dict keys (data['checkpoint_id'], data["resume_context"]). A
    non-200-non-404 response (auth failure, validation error, upstream 500)
    has a different body shape than a successful one, and direct key access
    on that raised a raw KeyError instead of surfacing what actually went
    wrong. Returns False (and prints a clean message) if any required field
    is missing; caller should typer.Exit(1) in that case.
    """
    missing = [f for f in fields if f not in data]
    if missing:
        console.print(
            f"[red]Unexpected server response — missing field(s): "
            f"{', '.join(missing)}. Raw response: {data!r}[/red]"
        )
        return False
    return True


@app.command()
def analyze(
    file: str = typer.Argument(..., help="Path to the file to analyze"),
    token_budget: int = typer.Option(500, help="Max tokens for the summary"),
    query: str = typer.Option("", help="What you want to know (improves relevance)"),
    raw: bool = typer.Option(False, "--raw", help="Print only the summary text"),
):
    """Summarise a large file (CSV, JSON, PDF, Excel, code, logs) into a
    token-budgeted digest.

    Runs FileIntelligence locally — no server and no API key needed, so
    this works in a plain shell, a script, or CI. The same capability is
    available over HTTP at POST /api/analyze and inside Claude Code as
    the `analyze` plugin skill.
    """
    from pathlib import Path

    from rich.console import Console

    from tokenmizer.filters.file_intelligence import FileIntelligence

    console = Console()
    path = Path(file)
    if not path.exists():
        console.print(f"[red]File not found:[/red] {file}")
        raise typer.Exit(1)
    if not path.is_file():
        console.print(f"[red]Not a file:[/red] {file}")
        raise typer.Exit(1)
    if token_budget <= 0:
        console.print("[red]--token-budget must be positive[/red]")
        raise typer.Exit(1)

    try:
        content = path.read_bytes()
    except OSError as e:
        console.print(f"[red]Could not read {file}:[/red] {e}")
        raise typer.Exit(1) from e

    try:
        result = FileIntelligence().process(
            content, path.name, token_budget=token_budget, query=query
        )
    except Exception as e:
        console.print(f"[red]Analysis failed:[/red] {type(e).__name__}: {e}")
        raise typer.Exit(1) from e

    if raw:
        print(result.content)
        return

    # A digest can be BIGGER than its source when the source is tiny — a
    # three-row CSV becomes a schema, column types and summary statistics.
    # That is correct behaviour and the header used to report it as
    # "-536% smaller", which reads as a broken program on the first
    # command a new user runs. Say what actually happened instead.
    console.print(f"\n[bold]{path.name}[/bold]  [dim]({result.file_type})[/dim]")
    if result.savings_pct > 0:
        change = f"{result.savings_pct:.0f}% smaller"
    elif result.extracted_tokens > result.original_tokens:
        change = "larger — this file is already small enough to send as-is"
    else:
        change = "no change"
    console.print(
        f"[dim]{result.original_tokens:,} tokens -> {result.extracted_tokens:,} "
        f"({change}, via {result.strategy_used})[/dim]\n"
    )
    console.print(result.content)
    if result.was_truncated:
        console.print("\n[yellow]Trimmed to fit the token budget.[/yellow]")


@app.command()
def serve(
    host: str | None = typer.Option(
        None, help="Bind host (default: proxy_host from tokenmizer.yaml, or 127.0.0.1)"
    ),
    port: int | None = typer.Option(
        None, help="Bind port (default: proxy_port from tokenmizer.yaml, or 8000)"
    ),
    config: str | None = typer.Option(None, help="Path to tokenmizer.yaml"),
    reload: bool = typer.Option(False, help="Auto-reload on code changes (dev only)"),
    workers: int = typer.Option(1, help="Number of worker processes"),
):
    """Start TokenMizer proxy + dashboard."""
    import os

    import uvicorn

    if config:
        os.environ["TOKENMIZER_CONFIG"] = config

    # host/port come from settings, NOT hardcoded typer defaults ("0.0.0.0",
    # 8000) completely independent of Settings.proxy_host/proxy_port —
    # tokenmizer.yaml shipped those as documented config, but editing
    # them did nothing at all. Now an explicit --host/--port flag always
    # wins (keeps the Dockerfile's hardcoded `--host 0.0.0.0` unaffected);
    # absent a flag, the config file's value is used.
    from tokenmizer.config.settings import get_settings
    settings = get_settings()
    actual_host = host if host is not None else settings.proxy_host
    actual_port = port if port is not None else settings.proxy_port

    if workers > 1:
        console.print(
            f"[yellow]Note:[/yellow] --workers {workers} starts multiple "
            "OS processes. Graph and checkpoint writes are safe across them "
            "(per-row storage under a cross-process lock), but analytics, "
            "the semantic cache and — unless state_backend is sqlite — rate "
            "limits are per process. Keep storage_dir on a local disk: "
            "file locks are unreliable on NFS."
        )

    console.print(Panel.fit(
        "[bold green]TokenMizer[/bold green]\n"
        f"[dim]Proxy:     http://{actual_host}:{actual_port}/v1/chat/completions[/dim]\n"
        f"[dim]Dashboard: http://{actual_host}:{actual_port}[/dim]\n"
        f"[dim]API Docs:  http://{actual_host}:{actual_port}/docs[/dim]\n"
        f"[dim]Health:    http://{actual_host}:{actual_port}/health[/dim]",
        border_style="green",
    ))

    uvicorn.run(
        "tokenmizer.api.app:app",
        host=actual_host,
        port=actual_port,
        reload=reload,
        workers=workers if not reload else 1,
        log_level="info",
    )


@app.command()
def stats(
    session_id: str | None = typer.Argument(None, help="Session ID (optional)"),
    server: str = typer.Option("http://localhost:8000", help="TokenMizer server URL"),
    api_key: str | None = typer.Option(None, envvar="TOKENMIZER_API_KEY"),
):
    """Print session/global analytics."""
    from urllib.parse import quote

    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    url = f"{server}/api/stats"
    if session_id:
        # session_id must never be interpolated raw into the query
        # string — a session_id containing '&', space, or other reserved
        # URL characters produced a malformed or misdirected request
        # (same class of bug already fixed in the MCP server).
        url += f"?session_id={quote(session_id, safe='')}"

    r = _cli_get(url, headers, timeout=5)
    if r.status_code != 200:
        # Status must be checked explicitly: without it a non-200
        # response (e.g. an auth failure) still had `.json()` called on
        # it, which often succeeds and returns something like
        # {"detail": "..."}; `.get("daily", {})` on that silently
        # returned {} and the command printed all-zero stats with no
        # indication anything had gone wrong.
        console.print(f"[red]Error: {r.text}[/red]")
        raise typer.Exit(1)
    data = r.json()

    d = data.get("daily", {})
    console.print(Panel.fit(
        f"[bold]Daily Stats[/bold]\n"
        f"[green]Requests:     {d.get('requests', 0):,}[/green]\n"
        f"[green]Tokens saved: {d.get('tokens_saved', 0):,} ({d.get('savings_pct', 0):.1f}%)[/green]\n"
        f"[yellow]Cost saved:   ${d.get('cost_saved_usd', 0):.4f}[/yellow]",
        border_style="green",
    ))
    _print_durability(server, headers)


def _print_durability(server: str, headers: dict) -> None:
    """Print what `/health` knows about writes that did not land.

    Savings are the pleasant number; this is the one that matters. A
    deployment whose checkpoints have been failing all day still reports
    a cheerful token count, and the operator reading it has no idea their
    memory is gone — `/health` and the dashboard already said so, and
    `tokenmizer stats` was the surface that did not.

    A health call that itself fails is reported, never assumed healthy:
    "could not read" and "nothing wrong" are different answers.
    """
    import httpx

    try:
        r = httpx.get(f"{server}/health", headers=headers, timeout=5)
        h = r.json() if r.status_code == 200 else None
    except (httpx.HTTPError, ValueError):
        h = None

    if h is None:
        console.print(Panel.fit(
            "[yellow]Durability: could not read /health[/yellow]\n"
            "[dim]Not the same as healthy — the counters below are unknown.[/dim]",
            border_style="yellow",
        ))
        return

    failures = h.get("persist_failures") or {}
    unreadable = h.get("sessions_with_unreadable_graph") or []
    no_durability = h.get("sessions_without_durable_storage") or []
    data_loss = h.get("sessions_with_data_loss") or []
    ckpt_broken = h.get("checkpoint_storage_broken")
    ckpt_loss = h.get("checkpoint_data_loss")

    if h.get("status") == "ok":
        console.print(Panel.fit(
            "[green]Durability: ok[/green]\n"
            "[dim]No failed writes, unreadable graphs or data loss.[/dim]",
            border_style="green",
        ))
        return

    lines = ["[bold red]Durability: DEGRADED[/bold red]"]
    for path, n in sorted(failures.items()):
        if n:
            lines.append(f"[red]Failed writes ({path}): {n:,}[/red]")
    if unreadable:
        lines.append(f"[red]Sessions with an unreadable graph: {len(unreadable)}[/red]")
    if no_durability:
        lines.append(f"[red]Sessions with no durable storage: {len(no_durability)}[/red]")
    if data_loss:
        lines.append(f"[red]Sessions that lost stored memory: {len(data_loss)}[/red]")
    if ckpt_broken:
        lines.append("[red]Checkpoint storage is broken[/red]")
    if ckpt_loss:
        lines.append("[red]Checkpoint data was lost to corruption recovery[/red]")
    lines.append("[dim]Full detail: GET /health[/dim]")

    console.print(Panel.fit("\n".join(lines), border_style="red"))


@app.command()
def checkpoint(
    session_id: str | None = typer.Argument(
        None, help="Session ID (default: the current directory name)"),
    server: str = typer.Option("http://localhost:8000"),
    api_key: str | None = typer.Option(None, envvar="TOKENMIZER_API_KEY"),
    level: str = typer.Option("standard", help="Resume level: critical | standard | full"),
):
    """Create a manual checkpoint and show resume context."""
    from urllib.parse import quote

    if level not in ("critical", "standard", "full"):
        console.print(f"[red]Invalid --level {level!r}: use critical, standard or full[/red]")
        raise typer.Exit(2)

    session_id = _resolve_session_id(session_id)

    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    r = _cli_post(
        f"{server}/api/checkpoint?session_id={quote(session_id, safe='')}",
        headers, timeout=30,
    )
    if r.status_code != 200:
        console.print(f"[red]Error: {r.text}[/red]")
        raise typer.Exit(1)

    data = r.json()
    if not _require_fields(data, "checkpoint_id", "resume_tokens"):
        raise typer.Exit(1)

    console.print(Panel.fit(
        f"[green]Checkpoint created[/green]\n"
        f"[dim]ID:            {data['checkpoint_id']}[/dim]\n"
        f"[dim]Nodes:         {data.get('node_count', 0)}[/dim]\n"
        f"[dim]Resume tokens: {data['resume_tokens']}[/dim]\n\n"
        f"[bold]Resume context ({level}):[/bold]\n"
        f"{data.get('resume_' + level) or data.get('resume_standard', '')}",
        border_style="green",
    ))


@app.command()
def resume(
    session_id: str | None = typer.Argument(
        None, help="Session ID (default: the current directory name)"),
    server: str = typer.Option("http://localhost:8000"),
    level: str = typer.Option("standard", help="critical | standard | full"),
    api_key: str | None = typer.Option(None, envvar="TOKENMIZER_API_KEY"),
):
    """Get the resume context for a session checkpoint."""
    from urllib.parse import quote

    session_id = _resolve_session_id(session_id)

    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    r = _cli_get(
        f"{server}/api/resume/{quote(session_id, safe='')}?level={level}",
        headers, timeout=10,
    )
    if r.status_code == 404:
        console.print(
            f"[yellow]No checkpoint found for session: {session_id}, and its "
            f"graph memory is empty. Chat through the proxy with this "
            f"session_id first, or run `tokenmizer checkpoint`.[/yellow]")
        raise typer.Exit(1)
    if r.status_code != 200:
        # Every status needs handling, not just 404: any OTHER
        # failure status (401, 500, ...) fell through to `data =
        # r.json()` and then `data["resume_context"]`, which raised a
        # raw KeyError on that response's different body shape instead
        # of surfacing the actual server error.
        console.print(f"[red]Error: {r.text}[/red]")
        raise typer.Exit(1)

    data = r.json()
    if not _require_fields(data, "resume_context", "token_count"):
        raise typer.Exit(1)

    source = "live graph" if data.get("source") == "live_graph" else "checkpoint"
    console.print(Panel(
        data["resume_context"],
        title=f"[green]Resume — {session_id[:16]}... "
              f"({data['token_count']} tokens, from {source})[/green]",
        border_style="green",
    ))


@app.command()
def forget(
    session_id: str = typer.Argument(..., help="Session to delete"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Do not ask for confirmation"),
    server: str = typer.Option("http://localhost:8000", help="TokenMizer server URL"),
    api_key: str | None = typer.Option(None, envvar="TOKENMIZER_API_KEY"),
):
    """Delete a session's memory, checkpoints and cached answers."""
    from urllib.parse import quote

    if not yes and not typer.confirm(
            f"Delete everything TokenMizer remembers about '{session_id}'? "
            "This cannot be undone"):
        raise typer.Exit(1)
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    r = _cli_delete(f"{server}/api/session/{quote(session_id, safe='')}", headers, timeout=30)
    if r.status_code == 404:
        console.print(f"[yellow]No session '{session_id}' that this key owns.[/yellow]")
        raise typer.Exit(1)
    if r.status_code != 200:
        console.print(f"[red]Error: {r.text}[/red]")
        raise typer.Exit(1)
    d = r.json().get("deleted", {})
    if not any(v for k, v in d.items() if k not in ("analytics_rows_unlinked", "owner")):
        console.print(f"[yellow]Nothing was stored for '{session_id}'.[/yellow]")
        return
    console.print(f"[green]Forgot '{session_id}':[/green] {d.get('graph', 0)} memory nodes, "
                  f"{d.get('checkpoints', 0)} checkpoints, {d.get('archived_turns', 0)} archived turns, "
                  f"{d.get('cache_entries', 0)} cached answers.")


@app.command("reassign-sessions")
def reassign_sessions(
    to_key: str = typer.Option(..., "--to-key", envvar="TOKENMIZER_NEW_API_KEY",
                               help="The API key that should own the sessions"),
    from_key: str | None = typer.Option(None, "--from-key",
                                           help="The old API key"),
    from_dev: bool = typer.Option(False, "--from-dev",
                                  help="Sessions created while no API key was set"),
    config: str | None = typer.Option(None, help="Path to tokenmizer.yaml"),
):
    """Give an old key's sessions to a new key, after rotating it.

    Sessions belong to the key that created them, so after a rotation (or
    after setting the first key on a dev-mode deployment) they are
    unreachable until moved. Run on the host that holds storage_dir.
    """
    import os

    from tokenmizer.preferences import PreferenceStore
    from tokenmizer.security.ownership import (
        DEV_PRINCIPAL,
        OwnershipStore,
        principal_for_key,
    )

    if from_dev == bool(from_key):
        console.print("[red]Pass exactly one of --from-key or --from-dev.[/red]")
        raise typer.Exit(2)
    if config:
        os.environ["TOKENMIZER_CONFIG"] = config
    from tokenmizer.config.settings import get_settings
    storage = get_settings().graph_checkpoint.storage_dir
    old = DEV_PRINCIPAL if from_dev else principal_for_key(from_key or "")
    new = principal_for_key(to_key)
    moved = OwnershipStore(storage_dir=storage).reassign(old, new)
    prefs = PreferenceStore(storage_dir=storage).reassign(old, new)
    # Ownership is read from disk on every request: no restart needed.
    console.print(f"Moved {moved} session(s) and {prefs} preference(s) in {storage}.")


@app.command()
def mcp():
    """Run the MCP stdio server (same entrypoint as `tokenmizer-mcp`).

    Registries that install a pypi package and invoke it by the package's
    own name (`uvx tokenmizer`, `pip install tokenmizer && tokenmizer`)
    reach this CLI, not the separate `tokenmizer-mcp` console script — the
    MCP server.json schema has no field to point them at a differently
    named entry point (see server.json's `packageArguments`, which passes
    `mcp` to land here). Without this subcommand, a registry using that
    convention got Typer's usage text instead of an MCP JSON-RPC
    handshake and treated the server as broken.
    """
    from tokenmizer.mcp.server import run_stdio_server
    run_stdio_server()


@app.command()
def verify(
    command: Annotated[list[str], typer.Argument(help="Executable and arguments after --")],
    reuse: Annotated[bool, typer.Option(help="Reuse a pass if its inputs still match")] = False,
    input_file: Annotated[list[Path] | None, typer.Option("--input", help="Additional input file")] = None,
    store: Annotated[Path | None, typer.Option(help="Override the local verification database")] = None,
) -> None:
    """Run a check and record its actual outcome for the next agent session."""
    from tokenmizer.verification import receipt_store, run_verification

    try:
        status = run_verification(
            command, reuse=reuse, inputs=input_file or [], cwd=Path.cwd(),
            store=store or receipt_store(),
        )
    except (OSError, sqlite3.Error) as exc:
        typer.echo(f"Verification failed: {exc}", err=True)
        raise typer.Exit(1) from exc
    raise typer.Exit(status)


@app.command("verification-context")
def verification_context_command(
    claude_hook: Annotated[bool, typer.Option(help="Read a Claude Code SessionStart payload")] = False,
    store: Annotated[Path | None, typer.Option(help="Override the local verification database")] = None,
) -> None:
    """Load verification evidence for this workspace."""
    from tokenmizer.verification import receipt_store, verification_context

    try:
        cwd = Path.cwd()
        if claude_hook:
            payload = json.load(sys.stdin)
            if payload["hook_event_name"] != "SessionStart":
                return
            cwd = Path(payload["cwd"])
        context = verification_context(cwd, store or receipt_store())
    except (KeyError, ValueError, TypeError, OSError, sqlite3.Error) as exc:
        typer.echo(f"Could not read verification handoff: {exc}", err=True)
        raise typer.Exit(1) from exc
    if context:
        if claude_hook:
            typer.echo(json.dumps({"hookSpecificOutput": {
                "hookEventName": "SessionStart", "additionalContext": context,
            }}))
        else:
            typer.echo(context)

if __name__ == "__main__":
    app()
