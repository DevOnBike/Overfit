# Overfit — repository calibration for the test-analysis skills

Read this **in addition to** [`dotnet.md`](dotnet.md) when analysing `D:\Overfit\Tests`. It applies to
`overfit-assertion-quality`, `overfit-test-anti-patterns`, `overfit-test-gap-analysis`, `test-smell-detection` and `test-tagging`
alike, because they share one discovery-and-detection basis and therefore share its blind spots.

Every number below was measured against the suite on **2026-08-10** (2131 test methods, 2238 test
attributes), by running the skills and hand-checking what they reported. They are the two ways a run over
this repository goes wrong, and the one place where the rubric and the truth diverge on purpose.

## 1. Test discovery — `[Fact]` and `[Theory]` miss 13% of the suite

`dotnet.md` lists xUnit's markers as `[Fact]` and `[Theory]`. This repository subclasses `FactAttribute`
whenever a test needs a precondition, and a scan keyed on the two standard names silently skips every one:

| Marker | Count | What it means |
|---|---|---|
| `[Fact]` | 1847 | standard |
| `[LongFact]` | 178 | `Tests/LongFact.cs` — auto-sets `Skip`, so it is skipped by default; 10 s+ tests, real models, profilers |
| `[Theory]` | 91 | standard |
| `[ModelFact]` / `[SmallModelFact]` / `[Gpt2ModelFact]` | 41 / 9 / 6 | needs a model fixture outside the repo (`C:\gpt2`, `C:\qwen3b`, …) |
| `[FixtureFact]` | 37 | needs a `Tests/test_fixtures/**` file |
| `[LocalOnlyFact]` | 18 | `Tests/LocalOnlyFact.cs` — never runs in CI |
| `[LabFact]` | 9 | needs the live Kubernetes lab |
| `[ProductionAnomalyBaseFact]` | 2 | needs a trained anomaly base |

**Total 300 tests, 13% of the suite, invisible to the standard marker list.** Treat any attribute whose
name ends in `Fact` or `Theory` as a test marker.

**Do not report a skipped `[LongFact]` as a disabled or abandoned test.** The skip is the design — see
`Tests/README.md`. What *is* worth reporting is the opposite: a `[Fact(Skip = "...")]` whose reason has gone
stale, because that form is reserved here for bug-tracker skips that are supposed to come back.

## 2. Assertion detection — 62% of "assertion-free" findings were wrong

A per-method count of `Assert.*` calls reported **136 assertion-free tests** (6.4%). Reading them, **85 of
the 136 were false** — they assert through a project-local helper:

```
AssertBitExact  AssertBitIdentical  AssertClose  AssertMatchesSortedMedian
CheckFiniteDiff  AllocationAssert.NoPerCallAllocation  AssertFiniteLogits  …
```

Neither the skill bodies nor `dotnet.md` name this case, though both handle the analogous one for mock
verifications. Factoring a comparison into a named helper is *good* practice here — `CheckFiniteDiff` runs a
central-difference gradient check with a tolerance — and a report calling those tests unverified inverts the
finding.

**Rule: a call to a method defined in the test project whose name contains `Assert`, `Check`, `Expect` or
`Verify`, and whose body contains assertions, is an assertion.** Classify it by what the helper asserts, not
by its call site. Worked example: `ConvLayerPaddingStrideBiasTests.Backward_GradientsMatchFiniteDifference`
has zero `Assert.` calls and is one of the strongest tests in the tree.

Of the ~51 that survive, most live in `Tests/**/Diagnostics/` or are named `*SpeedTests` / `Dump*` /
`*Probe*`. **Those are deliberately assertion-free**: they print measurements and are `[LongFact]`-skipped,
per `CLAUDE.md`. Report them once as a category, not one finding each.

## 3. Where the rubric and the truth diverge — the does-not-throw test

`overfit-assertion-quality` calibrates *for* exception tests ("don't penalise the low assertion count") and has no
rule for their inverse. **xUnit has no `Assert.DoesNotThrow`** — deliberately — so a test whose subject is
"this construction must be accepted" can only end in `Assert.NotNull(thing)`, which the rubric scores as
trivial-only.

Measured on 2026-08-10: 5 of the 10 trivial-only findings in the whole suite were
`CheckpointedModuleSegmentWalkTests`, and a mutation run the same morning had already proved those tests go
**red** when the behaviour breaks — including the one that catches a cycle-detection regression nothing else
caught.

**The rubric measures the shape of an assertion; it cannot measure whether a test can fail.** Flag a
does-not-throw test only to suggest asserting something about the object as well, never as evidence the test
is weak. The verdict on "can this test fail" belongs to the `overfit-mutate` skill, which compiles and runs
the mutation instead of reasoning about it.

This is the same boundary `overfit-test-gap-analysis` sits on: its pseudo-mutation reasoning is a cheap triage that
says *where* to look. It is not evidence, and it must not be reported as if a mutation had been run. Use it
to rank targets, then pay for a real mutation on the survivors.

## 4. Coverage runs need the runsettings, or they measure the instrument

For `overfit-coverage-analysis`: coverage here is collected with

```powershell
dotnet test ./Tests/Tests.csproj -c Release --collect:"XPlat Code Coverage" --results-directory ./coverage
```

which emits Cobertura, the format the CRAP scripts read. **Use the repository's `coverlet.runsettings`.**
Without it the collector instruments the SIMD and decode hot loops and the suite runs **10–900× slower** on
Linux — measured, and the reason that file exists. A coverage run that appears to hang is usually this.

Two consequences for any coverage-derived finding:

- the hot namespaces excluded by `coverlet.runsettings` will read as uncovered. They are not; they are
  unmeasurable at acceptable cost. Say so rather than reporting a hole;
- 272 tests are skipped by default (`[LongFact]` and friends), so a default-run coverage number understates
  every path that only a real model or the live lab exercises.

## 5. House conventions that change what counts as a smell

- **One public test class per file, named after the subject.** A file with several classes is a real finding.
- **Tests and benchmarks may use LINQ**; `Sources/Main` may not. Do not carry a production rule into a test
  finding.
- **`[Trait]` already carries meaning here** (see `Tests/**` usage) — `test-tagging` must read existing traits
  before proposing its own vocabulary.
- **Fixtures live in `Tests/test_fixtures/`** and are copied to output. A `Path.Combine(AppContext.BaseDirectory,
  "test_fixtures", …)` is the sanctioned form, not a mystery guest. A hard-coded `C:\…` path IS one — but see
  the model-fixture markers in §1, where it is the documented design.
