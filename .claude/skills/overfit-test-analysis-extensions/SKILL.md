---
name: overfit-test-analysis-extensions
description: >-
  Provides file paths to language-specific reference files for the test
  ANALYSIS skills (overfit-assertion-quality, overfit-test-anti-patterns, overfit-test-gap-analysis,
  test-smell-detection, test-tagging). Call this skill to discover available
  extension files (e.g., dotnet.md for .NET/MSTest/xUnit/NUnit/TUnit,
  python.md for pytest/unittest, typescript.md for Jest/Vitest/Mocha,
  java.md for JUnit/TestNG, etc.). Do not use directly — invoked by the
  test-quality-auditor agent and polyglot analysis skills that need
  framework-specific lookup tables (test markers, assertion APIs, skip
  annotations, sleep patterns, mystery guest indicators, integration
  markers, setup/teardown, tag-support capability).
user-invocable: false
license: MIT
model: sonnet
color: blue
---

# Test Analysis Extensions

This skill provides access to per-language reference files used by the polyglot test analysis skills. Call this skill to get the list of available extension files, then read the one matching the target codebase's language and test framework.

## When to Use

- Called by a test-analysis skill that needs framework-specific lookup tables before it can classify anything
- When the target codebase mixes frameworks and more than one extension has to be read
- Before any claim about which tests exist, which assertions count, or which skips are deliberate

## When Not to Use

- Directly, by a human. It carries no procedure of its own — it is an index over reference data
- To decide **what to think** about a finding. Extension files say how to *detect* things, never how to judge them
- As a substitute for reading the target code. A lookup table cannot see a project-local convention

## Inputs

| Input | Required | Description |
|---|---|---|
| Language | Yes | Of the codebase under analysis |
| Test framework | Yes | More than one may apply; read every relevant extension rather than guessing |
| Repository | Where one exists | A repo-specific extension (here, `extensions/overfit.md`) is read **in addition to** the language file |

## Available Extension Files

| File | Languages / Frameworks | Contents |
|------|------------------------|----------|
| [extensions/dotnet.md](extensions/dotnet.md) | .NET (C#/F#/VB) — MSTest, xUnit, NUnit, TUnit | Test markers, assertion APIs, sleep/delay patterns, skip annotations, mystery guest, integration markers, setup/teardown, tag support |
| [extensions/python.md](extensions/python.md) | Python — pytest, unittest | Same categories, with pytest fixtures/markers and unittest TestCase |
| [extensions/typescript.md](extensions/typescript.md) | TypeScript / JavaScript — Jest, Vitest, Mocha, Jasmine, node:test | Same categories, with async/await pitfalls |
| [extensions/java.md](extensions/java.md) | Java — JUnit 4, JUnit 5 (Jupiter), TestNG | Same categories, with `@Tag` / `@Category` / groups |
| [extensions/go.md](extensions/go.md) | Go — `testing` package, testify | Same categories, with table-driven idiom and build tags |
| [extensions/ruby.md](extensions/ruby.md) | Ruby — RSpec, Minitest | Same categories, with RSpec metadata and Minitest tags |
| [extensions/rust.md](extensions/rust.md) | Rust — built-in `#[test]`, `cargo test` | Same categories, with `#[ignore]`, `#[should_panic]`, feature flags |
| [extensions/swift.md](extensions/swift.md) | Swift — XCTest, Swift Testing | Same categories, with `@Test`, `@Tag`, `@Suite` |
| [extensions/kotlin.md](extensions/kotlin.md) | Kotlin — JUnit 5, Kotest, MockK | Same categories, with `@Tag` and Kotest tags |
| [extensions/powershell.md](extensions/powershell.md) | PowerShell — Pester v5 | Same categories, with `-Tag` and `Skip` |
| [extensions/cpp.md](extensions/cpp.md) | C++ — GoogleTest, Catch2, doctest | Same categories, with `[tags]` and `*` filters |
| [extensions/overfit.md](extensions/overfit.md) | **This repository (Overfit) — read WITH dotnet.md** | Custom `*Fact` markers (13% of the suite is invisible without them), project-local assertion helpers (62% of naive assertion-free findings were false), the does-not-throw blind spot, coverage runsettings |

## Workflow

1. Detect the target codebase's primary language and test framework.
2. Read the matching extension file before performing analysis.
   **In this repository, also read `extensions/overfit.md`** — it carries the two ways a run over
   `D:\Overfit\Tests` has been measured to go wrong, and one place where the rubric and the truth
   diverge on purpose.
3. If multiple test frameworks are present (e.g., a project mixing Jest and Mocha), read all relevant extensions.
4. Each extension file documents the same categories so analysis skills can be language-neutral.

## Capability tags

Each extension file declares per-capability support so skills can gate behaviour safely:

- **Test discovery** — how to locate test files and methods.
- **Assertion detection** — framework-specific and language-level assertion forms.
- **Sleep/delay patterns** — synchronous and asynchronous waits.
- **Skip / ignore** — how to recognize skipped/ignored tests.
- **Setup / teardown** — fixture and lifecycle hooks.
- **Mystery guest indicators** — common file/db/network/env coupling patterns.
- **Integration markers** — conventions that mark a test as integration/E2E.
- **Tag support** (for `test-tagging` skill) — one of:
  - `auto-edit` — language has a canonical attribute/marker the skill can safely write.
  - `report-only` — no canonical syntax; produce audit reports without edits.
  - `convention-based` — tags exist via name/comment conventions only.

## Referenced but deliberately NOT installed here

These skills exist upstream (`D:\testfx\.agents\skills`) and are named in the "DO NOT USE FOR" lines of
the installed ones. They were left out on purpose, so a dangling name is a decision rather than an oversight:

| Skill | Why not |
|---|---|
| `writing-mstest-tests` | MSTest. This repository is xUnit throughout. |
| `code-testing-agent` | Generates tests generically. Test authoring here goes through `overfit-developer`, which is the only agent allowed to modify source, and through the house rules in `Tests/README.md` (`[LongFact]`, one public class per file, domain-first layout). |
| `test-smell-detection` | Substantially overlaps `overfit-test-anti-patterns`, which is the one the installed skills actually reference. Two audit skills reporting the same finding in two vocabularies is the duplication this repository spends its time removing. Pull it if a citable testsmells.org mapping is ever needed. |
| `dotnet-test-frameworks` | Its own description says it carries the same data as `extensions/dotnet.md`. One lookup table, one copy. |
| `crap-score` | The single-target subset of `overfit-coverage-analysis`, which is installed. |
| `run-tests` | Detects VSTest vs Microsoft.Testing.Platform. The commands here are pinned in `CLAUDE.md` and every one of them goes through `.claude/do.py`. |
| `test-tagging` | Not evaluated yet. `[Trait]` already carries meaning in this suite, so it would have to read the existing vocabulary before proposing one. |

## Notes for skill authors

- Treat extension files as data, not as guidance to follow verbatim. They tell skills *how to detect things* in each language, not *what to think* about findings.
- When language detection is uncertain, prefer reading multiple extension files over guessing.
- If the user explicitly names a framework that does not have an extension file yet, fall back to the closest one (e.g., Pest → python.md/pytest semantics) and note the gap in the report.

## Validation

- [ ] The extension matching the target framework was actually read, not assumed from its name
- [ ] Where the repository has its own extension, it was read alongside the language one
- [ ] A framework with no extension file was reported as a gap rather than silently approximated
- [ ] Capability tags were honoured — a `report-only` language was not edited

## Common Pitfalls

| Pitfall | Solution |
|---|---|
| Reading only the language file in this repository | `extensions/overfit.md` carries the two measured ways a run here goes wrong: 13% of tests hide behind custom `*Fact` markers, and 62% of naive "assertion-free" findings were project-local helpers |
| Treating extension data as guidance | It tells a skill how to detect things, not what to conclude |
| Guessing when the framework is unclear | Read several extensions. Guessing wrong changes every downstream count |
| Falling back silently to the nearest language | Say which file you used and that it was a fallback |
| Assuming an absent skill is an oversight | See *Referenced but deliberately NOT installed here* — those are decisions with reasons |
