# Verification handoffs

Run important checks through TokenMizer so a new agent session can see what
passed and what still needs attention.

    tokenmizer verify --reuse -- git diff --check
    tokenmizer verify -- ant test.ecj11
    tokenmizer verification-context

The Claude Code plugin loads this context on startup, resume, and compaction.
The hook reads local receipts and does not run the commands it reads. For
other clients, add the output of the last command to the startup context.

A failed command remains in the handoff until that exact command succeeds in
the same directory. Receipts include the exit code and a short, redacted
excerpt of the failure. Values supplied via flags such as --api-key and
--password are hidden in the saved command and failure excerpt. Receipts are
stored locally under
~/.tokenmizer/verification.sqlite3. Checks still stream their normal output.

By default every verification command runs. Use --reuse for repeatable
checks whose inputs can be fingerprinted. A cached pass requires the same
command, workspace contents, effective Git settings, child-process environment,
and executable bytes.
Use --input PATH for each additional input file outside Git, such as a
toolchain lockfile. Changes during a run prevent its pass from being reused.
Run checks directly when their result depends on inputs the wrapper cannot
verify, such as a live network service or untracked external dependencies.


## Live restart example

The [Lombok #2792 task](https://github.com/projectlombok/lombok/pull/2792)
uses the public source revision 9b3e84717d301d7a6829420f5849cf1465e73131.
From the same workspace, run the two checks through the verification CLI.

    tokenmizer verify -- ant test.compile
    tokenmizer verify -- ant test.ecj11

The live run used an offline SWE-bench container for those exact Ant targets.
Compilation passed. The ECJ check failed because version 3.16.0 was missing
from the dependency cache. The prepared container used the official ECJ jar,
an Ivy descriptor for the required master configuration, and the Lombok
Java agent built with ant dist.

A fresh Codex session received the saved blocker and compile pass through a
session-local startup hook, with no task recap in the prompt. It issued one
retry of the ECJ check. The retry exited 0 with 301 JUnit passes. The stored
handoff then had two passing checks and zero blockers. The agent issued no
separate compile command. Ant still ran the ECJ target's usual prerequisites.

For the same build environment, use the SWE-bench image
swebench/sweb.eval.x86_64.projectlombok_1776_lombok-2792 at digest
sha256:2dbdac87af9932054ee3f0ebbf4d58c0ade297bc616a249c528a171f6ea5b3f1.
Wrap docker exec -w /testbed CONTAINER ant TARGET with tokenmizer verify
when the workspace is on the host. Load tokenmizer verification-context in
the new session and retry the same recorded command after resolving its
blocker. This example verifies a restart on one real task.

---

[← Back to the README](../README.md)
