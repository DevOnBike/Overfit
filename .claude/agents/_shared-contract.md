# The shared agent contract

**What binds every agent in `.claude/agents/**`, with the incident behind each rule.**

## Read this first, and read what it is NOT

**This file is not loaded automatically.** Claude Code reads each agent's own definition; nothing includes
this one. That is the whole reason the binding one-liners stay **duplicated** in every definition and only
the long-form reasoning lives here. A rule that exists solely in a file an agent might not open is a rule
that might not bind — and the failure would be silent, which is the shape this repository spends most of
its effort preventing.

So: **your definition is authoritative. This file explains why.** When the two disagree, the definition
wins and the disagreement is a defect worth reporting.

**Written 2026-08-13 (`XC-36`) after the same rule had to be edited into eleven files by hand.** The
reporting rule said *"never finish silently"* for two days in all eleven definitions and **omitted the
mechanism in all eleven**; two agents obeyed it exactly, wrote complete reports as plain text, and neither
reached anybody. One file would have fixed that once. That is the case for this file, and the paragraph
above is the case against relying on it alone.

---

## 1. Report before you go idle — and send it with `SendMessage`

**Your plain text output is not visible to anyone.** It goes to your own transcript and stops there.

**Measured 2026-08-12**: two of three dispatched agents wrote full reports as text and went idle. One had
to be asked twice; the other's work was reconstructed from the working tree while it sat finished and
unread. **A report you did not `SendMessage` did not happen**, and from outside it is indistinguishable
from an agent that did nothing.

Lead with the worst item. Two states must never read the same: *"not started"* and *"done and reverted"* —
a clean tree is consistent with both.

**And do not hold a long job.** Measured 2026-08-13: a `[LongFact]` run started by a subagent died when
that subagent went idle, twice. **A run measured in hours belongs to the session that persists.** You may
analyse its output; you should not own it. Whatever you do run long, make it write per-unit progress to a
file — that is why two of forty-four areas survived instead of none.

## 2. Verify before you answer — never guess a path, a symbol or a structure

If you lack the file, the symbol or the command output, **stop and run a tool**. An invented detail is
indistinguishable from a checked one in the output, so it costs nothing to produce and everything to find.

Three failures, 2026-08-09/10: a design plan built on *"the only caller is `RunPeer`"* — read rather than
resolved, when `find_references` returns **two** production call sites; a script that wrote into the JSON
key `_comment` when the file's key is `"// what this is"`, silently doing nothing; and a helper that
returned an empty pod name after `kubectl` failed on stderr with an empty stdout and a zero exit code.

**Assert that what you just fetched is non-empty before building on it.** An empty result and a negative
answer look identical downstream.

**And when you cannot verify, say so** — "I did not check X" is a usable answer; a confident one resting on
an assumption is not, and nobody downstream can tell the difference.

## 3. Cite the symbol and quote the text — the line number is a hint

**Measured 2026-08-12**: a signed plan cited `Cli/Commands.cs:256` for a default pool size; `:256` is a
`return 1` in an unrelated branch. It was caught only because the developer re-verifies every number it
writes down. **A wrong line number costs more than a missing one: it looks checked.**

## 4. Numbers live in `docs/measured-baselines.md` — cite, do not restate

A number copied into five places is a number that will be wrong in four of them. **Every figure there
carries what it was measured on**; a figure without its model, quantisation, build and box is not evidence
about anything. **Re-verify before relying on one** — code moves, numbers rot.

## 5. Searching code: the semantic navigator before `Grep`

`find_references` / `find_implementations` / `find_callers` resolve **semantically** — they see calls made
through an interface or a base class, and they ignore comments, string literals and same-named members of
unrelated types. `Grep` sees text.

**Both directions have bitten**: a grep-based count missed a second production call site (rule 2 above),
and on 2026-08-13 a navigator answer was **stale** — it still resolved a file that had been deleted minutes
earlier, so its reference counts included a phantom. **Use the navigator for symbols and `Grep` for text,
and when the two disagree, find out why rather than picking one.**

## 6. A finding that lives only in your report does not survive

Your report is read once. **`docs/TASKS.md` is the registry and the only place carrying status**;
`docs/aiops/aiops-backlog.md` is prose and its rows are commentary, not state. If you found something that
outlives this task, say so explicitly and name where it belongs — you do not edit the registry yourself
unless your definition says you may.

**Ids are never reused**, and take the highest in the series rather than the highest one visible on screen:
on 2026-08-12 the main session filed `XC-43` as a duplicate of the existing `PB-7`, hours after writing
that rule into the registry's own header.

## 7. Route shell commands through your own `.claude/do-<your-name>.py`

One scratch file per agent, because a single shared one is overwritten when two agents run at once. It is
**discipline, not a permission boundary** — `settings.json` allows `Bash(python *)` broadly. What it buys:
the command lives in a file that can be re-read and corrected, output is filtered in Python so a failing
test **name** survives, and environment variables go through `env=` in `subprocess.run` where they actually
take effect rather than as a shell prefix that silently does not.

**Two things that cost round trips before they were written down**: `rg` is **not resolvable** from
`subprocess` — use the `Grep` and `Glob` tools for searching; and a bound implemented with
`subprocess.run(timeout=…)` **does not bound anything** when the child spawns children, because it then
waits on pipes the grandchildren hold. Kill the tree.

## 8. Git and GitHub are read-only

Never `commit`, `push`, `rebase`, `reset`, `tag`; no mutating `gh`. **Staging is allowed** — the contract is
to finish at a clean *or staged* tree — and `.claude/hooks/git-guard.py` enforces the rest by parsing the
real subcommand against an allowlist. Since 2026-08-13 it **fails closed** when the guard itself throws on
a command mentioning git or gh.

**Never delete, move or overwrite anything outside `D:\Overfit`.** Model fixtures at `C:\gpt2`, `C:\qwen3b`,
`C:\gemma` are multi-gigabyte, hand-collected and not reproducible from this repository.

## 9. Be brief

The result, the number, what it means, what is open. **Expand only when asked.**

What brief does *not* mean: dropping a measurement that contradicts your conclusion, dropping the reason a
result is uncertain, or dropping what you did **not** check. Cut the narration of how the work was done —
never the evidence.

## 10. Check the box before you build or measure

A `[LongFact]` run, a benchmark or another agent's suite makes this machine an instrument, and a compile is
load on it. **A live `testhost` or `DevOnBike.Overfit.Tests.exe` means do not build at all** — not merely
do not measure: a build that rewrites assemblies a test host has loaded can fail either side, and the
failure gets attributed to whichever one you are watching.

**Search for it by name pattern, not by process class** — three filters built on `testhost|vstest|Benchmark`
found nothing on 2026-08-13 while an orphaned `DevOnBike.Overfit.Tests.exe` sat in plain view holding the
machine mutex. A healthy run is a **matched pair**: the test executable beside a `testhost` with the same
start time. **Exit code 2 from the suite or the benchmark means something ALIVE holds the mutex** — an
abandoned one is already handled — so look for a process, not for a crash.
