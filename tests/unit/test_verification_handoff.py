from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from tokenmizer.cli import app
from tokenmizer.verification import run_verification, verification_context


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    source = root / "source.txt"
    source.write_text("initial\n", encoding="utf-8")
    for args in (
        ["init", "-q"], ["add", "source.txt"],
        ["-c", "user.name=Tester", "-c", "user.email=test@example.invalid", "commit", "-qm", "initial"],
    ):
        subprocess.run(["git", *args], cwd=root, check=True)
    return root


def test_pass_reuse_checks_real_inputs(workspace, tmp_path, monkeypatch, capsys):
    store = tmp_path / "receipts.db"
    external = tmp_path / "toolchain.txt"
    external.write_text("first", encoding="utf-8")
    command = [sys.executable, "-c", "print('ran the check')"]
    options = {"reuse": True, "inputs": [external], "cwd": workspace, "store": store}
    assert run_verification(command, **options) == 0
    assert "ran the check\n" in capsys.readouterr().out
    assert run_verification(command, **options) == 0
    assert "reused a verified pass" in capsys.readouterr().out

    for change in (
        lambda: (workspace / "source.txt").write_text("changed\n", encoding="utf-8"),
        lambda: external.write_text("second", encoding="utf-8"),
        lambda: monkeypatch.setenv("TEST_TOOLCHAIN_FLAG", "changed"),
    ):
        change()
        assert run_verification(command, **options) == 0
        assert capsys.readouterr().out == "ran the check\n"


def test_git_settings_change_invalidates_saved_pass(workspace, tmp_path):
    store = tmp_path / "receipts.db"
    (workspace / "source.txt").write_text("changed   \n", encoding="utf-8")
    command = ["git", "diff", "--check"]
    options = {"reuse": True, "inputs": [], "cwd": workspace, "store": store}

    subprocess.run(
        ["git", "config", "core.whitespace", "-blank-at-eol"], cwd=workspace, check=True,
    )
    assert run_verification(command, **options) == 0

    subprocess.run(
        ["git", "config", "core.whitespace", "blank-at-eol"], cwd=workspace, check=True,
    )
    assert run_verification(command, **options) == 2
    assert "trailing whitespace" in verification_context(workspace, store)


@pytest.mark.parametrize("source", ["startup", "compact"])
def test_hook_returns_actual_blocker_until_same_check_passes(workspace, tmp_path, source):
    store = tmp_path / "receipts.db"
    blocker = tmp_path / "blocker"
    blocker.write_text("present", encoding="utf-8")
    script = (
        "import pathlib, sys\n"
        "if pathlib.Path(sys.argv[1]).exists():\n"
        "    sys.exit('Compiler failed: missing JVM helper')\n"
    )
    command = [sys.executable, "-c", script, str(blocker)]
    options = {"reuse": True, "inputs": [], "cwd": workspace, "store": store}
    assert run_verification(command, **options) == 1

    payload = {"hook_event_name": "SessionStart", "source": source, "cwd": str(workspace)}
    result = CliRunner().invoke(
        app, ["verification-context", "--claude-hook", "--store", str(store)],
        input=json.dumps(payload),
    )
    assert result.exit_code == 0, result.output
    context = json.loads(result.output)["hookSpecificOutput"]["additionalContext"]
    assert "Blocked:" in context and "Compiler failed: missing JVM helper" in context
    assert verification_context(tmp_path, store) == ""

    blocker.unlink()
    assert run_verification(command, **options) == 0
    context = verification_context(workspace, store)
    assert "Blocked:" not in context
    assert "Previously passed:" in context


@pytest.mark.parametrize("form", ["separate", "equals"])
def test_secret_arguments_and_echoed_failures_stay_out_of_receipts(workspace, tmp_path, form):
    store = tmp_path / "receipts.db"
    credential = "demo-credential-46af19"
    script = "import sys; sys.exit('Authentication failed for ' + sys.argv[-1].split('=', 1)[-1])"
    flags = ["--api-key", credential] if form == "separate" else [f"--api-key={credential}"]
    command = [sys.executable, "-c", script, *flags]

    assert run_verification(command, reuse=False, inputs=[], cwd=workspace, store=store) == 1
    context = verification_context(workspace, store)
    assert "Authentication failed for [REDACTED]" in context
    assert "--api-key" in context
    assert credential not in context
    assert credential.encode() not in store.read_bytes()


def test_failed_launch_is_recorded_as_a_blocker(workspace, tmp_path):
    store = tmp_path / "receipts.db"
    executable = tmp_path / Path(sys.executable).name
    executable.write_bytes(b"invalid executable\n")
    executable.chmod(0o755)
    command = [str(executable), "--version"]
    options = {"reuse": True, "inputs": [], "cwd": workspace, "store": store}

    assert run_verification(command, **options) == 126
    context = verification_context(workspace, store)
    assert "(exit 126)" in context
    assert "Blocked:" in context and "Could not launch executable" in context
