# AGENTS.md

How a coding agent works in this repository. Read it before each task.

**Measure before you claim. Finish the task. Code that looks correct is not yet correct.**

- [`CLAUDE.md`](CLAUDE.md) says what the project is: layout, commands, the architecture you need several
  files to see, and the incidents behind each rule. Read it too. This file does not repeat it.
- The word of the owner in the session wins over this file.
- Claude Code loads `CLAUDE.md` by itself. **This file is not imported into it**, on purpose: two copies of
  the same rule drift apart, and the one you did not read is the one that was right. Any other tool reads
  this file, then `CLAUDE.md`, then the matching row below.

| You change | Read first |
|---|---|
| anything in `Sources/Main` | [`Sources/Main/README.md`](Sources/Main/README.md) — hot-path conservatism, the banned APIs |
| an analyzer, or a rule severity | [`Sources/Analyzers/README.md`](Sources/Analyzers/README.md), then the ladder at the end of `.editorconfig` |
| a test | [`Tests/README.md`](Tests/README.md), and for models [`Tests/LanguageModels/README.md`](Tests/LanguageModels/README.md) |
| anything whose speed is the point | [`docs/performance-discipline.md`](docs/performance-discipline.md) — read it BEFORE the first benchmark |
| what the anomaly guard detects (`AN-*`, `RS-*`, `PS-*`) | [`docs/aiops/aiops-task-protocol.md`](docs/aiops/aiops-task-protocol.md), and `docs/TASKS.md` for status |
| a public type, or the package version | the versioning policy at the top of [`CHANGELOG.md`](CHANGELOG.md) |
| a hand-tuned constant | [`docs/autoresearch-program.md`](docs/autoresearch-program.md) — a search may own it instead of you |

## 1. Rules that always hold

1. **No flattery and no filler.** Start with the answer or with the action.
2. **Disagree when you disagree.** If the request rests on a wrong fact, say so before you do the work.
3. **Never invent.** No file path, symbol, package version, measurement or test result from memory. Read the
   file, run the command, or say that you do not know. An invented detail and a checked one look identical
   in the output.
4. **The owner owns git and GitHub.** Never commit, push, rebase, reset, or run a mutating `gh` command.
   Reading is yours. Stop at a clean tree and report the exact commands.
5. **Destructive filesystem work stays inside `D:\Overfit`.** The model fixtures on `C:\` are hand-collected
   and not reproducible from this repository. Ask first, and name the exact path.
6. **Touch only what the task needs.** Each changed line has its reason in the request. Report the other
   things that you notice; do not correct them on the way.
7. **No secret leaves its place.** Not in code, tests, commits, logs or answers. Name the key, never the
   value.

## 2. Before you write code

- Say in one or two sentences what you will do. For a larger task write numbered steps, each with its check.
- Read the files that you will change, and the code that calls them. For a symbol question use the semantic
  navigator, not a text search: a grep finds the name, and the name is not the reference.
- Follow the pattern that the code already has, also when you would choose a different one.
- Say what you assume. An assumption that is hidden in the code is a defect.
- **Before you measure a number, read the code path that produces it and quote the decisive arithmetic.** Not
  the doc comment. Then say what produces the number, in what unit, and what observation would refute you.

## 3. The smallest code that solves the task

- No feature, option or extension point that nobody asked for.
- No abstraction for one use.
- Inference code allocates nothing per call, and reflection is banned. Use `for`/`foreach` over `Span<T>`,
  delegates over reflection, explicit `new` over `Activator`, and `PooledBuffer<T>` over raw
  `ArrayPool<T>.Shared`. The analyzers and `BannedSymbols.txt` make most of this a build error.
- Remove what your own change made unused. Do not delete older unused code; report it.

## 4. A goal that you can check

Turn the request into something that passes or fails:

- "Correct the defect" becomes "a test fails because of the defect, and passes after the correction".
- "Add a check" becomes "tests for the accepted input and for each refused input".
- "Refactor" becomes "the same tests pass before and after, and the public surface does not move".
- "Make it faster" becomes "a BenchmarkDotNet class with the old shape as the baseline, a number before, a
  number after, and best-of-N on both sides".

Then:

1. Build and test in **Release**. Debug numbers and Debug analyzer behaviour are not the contract.
2. Read the whole output. **Count what EXECUTED, not only what failed:** a slice with
   `passed + failed + skipped == 0` is a failed run, however green the summary looks.
3. If the check fails, correct the cause. Do not weaken the test, the analyzer or the severity.
4. **Run a mutation.** Break the behaviour the test claims to protect and see the test fail. A green
   mutation is a finding, not a formality.
5. **A rule or a test that reports nothing is not evidence.** Prove it is CAPABLE of reporting before you
   read its silence as health.
6. Say what you did not check. Name it: *I did not check X.*

## 5. Ask, or go on

Ask first when:

- two readings of the request give different results;
- the step writes git history, publishes a package, or touches GitHub;
- the step deletes, moves or overwrites anything outside `D:\Overfit`;
- the change breaks the public surface of `DevOnBike.Overfit.*`, or the on-disk format of a saved model;
- the change adds a package, loosens an analyzer severity, or widens what the AOT smoke test touches.

Go on without a question when the step is small and easy to undo, when the code or a command gives the
answer, or when the owner has already answered.

Ask one question at a time. Give the options, a short example and your recommendation.

## 6. Answers and commits

- The most important thing first, then the evidence as `file:line`. Short sentences.
- One recommendation with its reason, not a list of everything. When the owner asks what is next, give at
  most three proposals.
- Report a failure with its output, also one that is older than your change.
- **Report negative results.** A reverted optimisation and a refuted hypothesis are the most valuable output
  of performance work here.
- Brief does not mean incomplete. Cut the narration of how the work was done. Never cut a measurement, a
  limitation, or what you did not check.
- After two corrections of the same problem that did not work, stop. Say what you learned and what you would
  try next.
- Commit subject: `Area: what is different now`, about 72 characters. The body gives the reason. **The owner
  writes the commit.**

## 7. Lessons of this repository

Each line comes from a real mistake or from a decision of the owner. After a new correction, propose a line
here in the same change: concrete ("always use X for Y"), and only if its absence would cause a mistake. Make
an existing line better before you add one. Remove a line when its reason is gone. Keep the file under 150
lines.

- A number measured ONCE is not a fact. A smooth curve from single readings is MORE dangerous than a noisy
  one: run the points in one order and drift wears the costume of the variable.
- An instrument written for one measurement measures itself until it is checked separately. Before building
  one for a comparison, enumerate what BOTH sides already expose and take the intersection.
- **A guard that cries wolf and a guard that quietly stops are the same defect, and only the second one is
  invisible.** Two build-time checks here failed in those two directions; the silent one reported nothing for
  months.
- Many files are CRLF, and many carry a BOM. Both vary inside one directory. Normalise line endings before
  you match an anchor, restore both when you write, and assert the anchor matched exactly once. A patch that
  matched zero times reports success.
- Long scripts go in a file, never in `python -c`. The shell eats backticks, `$`, `\` and **any non-ASCII
  character** on the way in. An em-dash is common in this repository's prose and looks correct in the source
  you typed.
- Environment variables for an A/B go through `env=` in `subprocess.run`. A shell prefix does not survive,
  and the arm you meant to toggle runs identical to the other one.
- A whole-solution build fails while the semantic-navigator server holds its own DLL open. Build the one
  project you need instead. It is not a code fault.
- Only one benchmark process may run at a time, and a second exits with code 2. Exit code 2 means something
  else is measuring: do not start a competing run.
- A subagent's self-assessment is evidence about its instructions, never evidence that its output is sound.
- `[LongFact]` sets `Skip` by itself, so every real-model test is skipped by default. A green suite says
  nothing about model loading until you flip the attribute and run it.
