# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project loosely adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Versioning policy

- **`MAJOR`** aligns with the targeted .NET runtime major (currently `10`, targeting `net10.0`). A `MAJOR` bump implies a runtime target change.
- **`MINOR`** is bumped for any breaking change to the public API surface or a significant new capability surface (new loader family, new training mode, new public client).
- **`PATCH`** is bumped for backwards-compatible fixes, performance work, internal improvements, additional model architectures within an existing loader family, and documentation.

"Public API" is the surface inside `DevOnBike.Overfit.*` reachable without `InternalsVisibleTo`. Anything accessed via `InternalsVisibleTo` (`DevOnBike.Overfit.Tests`, `Benchmarks`) is **not** part of the public contract and may change between any two patches.

Pre-release suffixes (e.g. `10.1.0-beta.1`) are used for surface changes that need real-world validation before the public release. Pre-releases are pushed to NuGet with the `-beta`, `-rc`, or `-preview` SemVer suffix.

## What this file covers, and what it does not — measured 2026-08-13

**This is a record of notable changes, not a per-release log, and the gap is larger than it looks.** Of the
**27 versions published on nuget.org** (10.0.4 through 10.0.31), **22 have no section here**. Only
`10.0.15`, `10.0.21`, `10.0.24`, `10.0.25` and `10.0.30` were ever stamped; everything else was folded into
whatever `[Unreleased]` held at the time and shipped without a heading.

Stated rather than quietly corrected, for two reasons. **Backfilling twenty-two sections from memory would
manufacture a record nobody can check** — the commits exist, the intent behind each release does not.
And a reader who assumes every published version is described here would draw a false conclusion from its
silence, which is the thing worth preventing.

**Two consequences to know when reading:**

- **For twenty-two published versions this file says nothing at all.** A reader cannot learn what changed
  in 10.0.26 through 10.0.29 from here; the commits are the only record. The **`[10.1.0]`** section (this
  was `[Unreleased]` until it was stamped on 2026-08-16) is accurate for what it describes — every one of
  the 58 API breaks it lists was introduced **after** 10.0.31 was published on 2026-07-23, so they belong
  to that release and not to an earlier one.
- **The one date in the file is unverified.** `## [10.0.30] - 2026-07-05` does not match nuget.org, which
  records 10.0.30 as published **2026-07-20** — 2026-07-05 is 10.0.29's publish date. Either the heading
  dates the work rather than the publish, or it is off by one release; nobody has said which, so it is left
  as it stands with this note beside it.

**Going forward: stamp `[Unreleased]` as `[<version>] - <publish date>` when the release is cut**, and use
the nuget.org publish date so the two records agree. `Scripts/plan_gate_check.py` does not check this and
neither does anything else — it is a habit, and this section exists because habits without a written
statement are how twenty-two versions went unrecorded.

## [Unreleased]

_Nothing yet._

## [10.2.0] - 2026-12-26

**This release ships the four binary breaks recorded under `[10.1.1]` below, because 10.1.1 was never
published.** `Scripts/api_compat_check.py` resolves the last package on nuget.org as **10.1.0**, not 10.1.1,
and returns **BREAKING**, exit code 1, with the same four findings that section lists
— `PersistentVectorStore..ctor`, `PersistentVectorStore.Load` and two `OverfitParallel.For` overloads.
**Nothing new broke here; the verdict is inherited.** Read `[10.1.1]` for the decision behind the `PATCH`
number and for the two behaviour breaks that no tool reports.

**This release is numbered `10.2.0` and not `10.1.2`, and that is the decision the policy requires to be
recorded here.** The policy at the top of this file bumps `MINOR` for a break. `[10.1.1]` deviated from it
deliberately; **that deviation does not carry over, because its justification was specific to its own
situation.** It read: publishing the build as 10.1.0 would have republished a breaking change under an
existing number. Both `10.1.2` and `10.2.0` avoid that, so the argument settles nothing between them.

**What settles it is that 10.1.1 was never published.** There is no installed base on it to preserve, so
the only consumer who exists is one upgrading from **10.1.0**, and that consumer meets all four binary
breaks at once. A project that recompiles is fine. A project that drops the new assembly beside an
unchanged compiled client — a plugin host, an application patched in place — gets a
`MissingMethodException`. A `PATCH` number tells it not to expect one. `MINOR` costs nothing and warns.

**Taken 2026-12-26 by Claude under the maintainer's instruction to proceed, not by the maintainer
directly.** It is one number in two files and is reversible; it is written down so that nobody later has
to infer why the number moved.

### Added

- **Four analyzer rules, `OVERFIT048`-`OVERFIT051`, ported from a sibling repository of the same owner.**
  They arrive as `GB051`, `GB052`, `GB056` and `GB058` and keep their behaviour; only the ids, the namespace
  and the nullability annotations changed. `OVERFIT048` is **`error`** - its three sites were corrected the
  same day. The other three are `warning` at zero sites. Both severities are recorded as a decision in
  `.editorconfig` rather than left at an implicit default.
  - `OVERFIT048` - a `catch (Exception)` or bare `catch` over awaited work that carries a live
    `CancellationToken`. A stopped host, or a client that hung up, becomes an ordinary failure and the caller
    carries on. Silent on a filter, on an earlier `OperationCanceledException` arm, on a block that ends in
    `throw;`, and on `CancellationToken.None`.
  - `OVERFIT049` - a JSON type answered by a minimal-API endpoint that is in no `JsonSerializerContext` of
    the assembly. Under Native AOT there is no reflection, so the request fails at run time with a 500
    instead of at build time. Gated on `build_property.EnableAotAnalyzer`, which the SDK sets from
    `IsAotCompatible`.
  - `OVERFIT050` - a `catch` block that throws a new exception without passing the caught one as its inner
    exception, so the message and the stack trace of the real error are gone.
  - `OVERFIT051` - `default` inside a conditional or switch expression that converts to a nullable value
    type. The compiler types the conditional from its OTHER branch, so `int? x = flag ? 7 : default` stores
    `0` and every `HasValue` downstream reads `true`. `default(int)` is exempt, because its author named the
    zero.

- **What the port measured, and what it refused to claim.** Every consuming project was built one at a time
  in Release with `-t:Rebuild`: `Main`, `Server`, `Server.AspNet`, `Cli`, `Anomalies`, `Mcp` and `Tests`.
  **`OVERFIT048` reports 3 distinct sites; the other three report 0.** A zero was not accepted as evidence.
  A probe file carrying one positive case per rule was compiled inside `Sources/Server.AspNet` - the only
  project with both minimal-API endpoints and the AOT property - and each of the three reported its own
  case, after which the probe was deleted. Without that arm the honest statement would have been "reports
  nothing", which does not distinguish a clean tree from a rule that cannot fire.

### Changed - cancellation now reaches the decode loop (one BINARY BREAK in `DevOnBike.Overfit.Server`)

- **A generation could not be stopped once it had started, and the engine said so in writing.** The server
  passed `HttpContext.RequestAborted` as far as the resource-pool rent and no further:
  `ChatCompletionExchange.Handle` took no token at all (the file had zero occurrences of the type), and
  `OverfitClient.SendAsync` handed its token to `Task.Run`, which only prevents the work from STARTING. So a
  client that hung up mid-stream left the CPU producing every remaining token into a dead socket, and at
  shutdown the host's 30-second `ShutdownTimeout` closed the connection while the decode thread kept going.
  The doc comment on `SendAsync` read *"cancellation cooperates only at the boundary; in-flight token
  generation is not interruptible mid-step"* - accurate, and now obsolete.

- **`ChatSession.Send` and `ChatSession.Complete` gained a token-taking OVERLOAD.** The check sits at the
  head of `EmitToken`, the single per-token funnel that both the speculative and the exact single-token
  path pass through, and it returns `true` - reusing the stop channel that end-of-text, a completed stop
  sequence and a closed constraint already use, so neither loop needed a second exit.
  - **An overload rather than a defaulted parameter, deliberately.** A defaulted token would hand all 74
    existing call sites `CancellationToken.None` silently, so the method would advertise a cancellation it
    never performs - the failure `OVERFIT041` exists to catch. The shorter overload promises nothing, and
    **not one of the 74 call sites was touched.**
  - **Granularity is ONE TOKEN, and it is pinned rather than described.** A token cancelled while a forward
    pass is in flight takes effect at the next sampled token - roughly 40 ms on a 3B Q4_K_M at this engine's
    measured decode rate. A token cancelled BEFORE the call still costs exactly one forward pass, because
    the loop samples before it emits and there is no pre-loop exit.
  - **A cancelled call returns the partial text; it does not throw.** The assistant turn is still appended
    with that partial text and `LastStats` still reports the tokens produced. An exception would force every
    host into the broad catch this release has already had to correct once.

- **BREAKING: `ChatCompletionExchange.Handle` takes a REQUIRED `CancellationToken`.** It is inserted after
  `sink` and before the optional `observer` / `clock`. This is a binary and source break for external hosts,
  and it is the right one: the package description tells a host to implement `IOpenAiResponseSink` and call
  this method, so a defaulted token would let every such host recompile, receive `None`, and keep exactly
  the defect the parameter removes - with nothing reported. A compile error asks the one question worth
  asking: which token governs this request. The single in-repo caller
  (`OverfitInferenceService.CompleteChat`) now passes its own.

- **On cancellation the exchange writes nothing further** - no final chunk, no `[DONE]`, and no body at all
  on the non-streaming path. A trailing chunk saying `finish_reason: "stop"` would report a model that
  finished, and a write to a closed socket throws anyway.

- **What the comparator measured, and what it does NOT cover.** `Scripts/api_compat_check.py` against
  baseline **10.1.0**: **BREAKING, exit 1, 6 blocking findings, up from 4.** The four pre-existing
  `BinaryBreaking` findings are unchanged. The two new ones are both
  `[4 SourceBreaking] AC-OVERLOAD-ADDED`, for `ChatSession.Send` and `ChatSession.Complete`, and the tool
  is explicit that this
  is *a risk, not a finding* - a recompiling consumer might bind to the new overload. **That risk does not
  apply here, and the reason is in the signatures rather than in an assurance:** the new overloads take five
  REQUIRED parameters, so no call with two, three or four arguments can bind to them. The 74 call sites
  compile unchanged and the suite is green.
  **The comparator does not see the `Handle` break at all.** `Scripts/api_compat_check.py` hard-codes
  `PACKAGE = "devonbike.overfit"` and `ASSEMBLY = "DevOnBike.Overfit.dll"`, so `DevOnBike.Overfit.Server`,
  `.Server.AspNet`, `.Mcp` and `.Extensions.AI` are **outside its scope**. The break above was found by
  reading the signature, not by the tool, and extending the comparator to the other published packages is
  open work. The release stays `10.2.0`: the policy's `MINOR` bump for a break has already been taken.

- **8 tests, and two mutations.** `Tests/LanguageModels/Chat/ChatSessionCancellationTests.cs` drives the
  loop with a fake session that cancels itself from INSIDE the generation, so the stop is counted rather
  than timed. Removing the guard failed **5** arms; inverting it failed **7**, including both
  no-cancellation arms. Each restore was byte-for-byte. Suite: **2886 passed, 0 failed, 289 skipped, 3175
  executed.** **Not covered:** no test drives `ChatCompletionExchange` or the ASP.NET endpoint with a
  cancelled token - the exchange's skip-the-tail behaviour rests on review, not on an arm.

### Fixed by the ported rules

- **A `CancellationTokenSource` in `AlertEngine` was constructed, read once, disposed - and never
  cancelled.** `OVERFIT048` pointed at the catch block; reading the code found something worse one level up.
  The engine passed `_cts.Token` to every `IAlertSink.SendAsync`, and no `Cancel()` call existed in that
  class or anywhere else in `Sources/Anomalies/Alerting`. So the dispatch advertised a cancellation it could
  not perform: a sink author sees a token, writes a cooperative loop around it, and that loop can never be
  entered. That is the `OVERFIT041` failure shape with a field instead of a default parameter.
  **The field is gone and the argument is now `CancellationToken.None`, said out loud in a comment.**
  Behaviour is unchanged and this is provable rather than asserted: a token that never fires and
  `CancellationToken.None` differ only in `CanBeCanceled` and in whether `Register` does anything, and no
  `IAlertSink` implementation reads either - measured, zero hits for `CanBeCanceled` or `.Register(` across
  `Sources/Anomalies`. The documented shutdown is unaffected, because `DisposeAsync` drains rather than
  cancels: it completes the writer and awaits the consumer.

- **An egress component answered `502 Bad Gateway` when the CLIENT hung up.** In one
  `Sources/Server.AspNet` request handler, a client disconnect makes `ctx.RequestAborted` fire, every
  awaited call inside the try throws `OperationCanceledException`, and the broad catch wrote
  `502 Bad Gateway` with the exception message - into a socket that was already gone. The component whose
  job is to say *which* side broke was recording a client disconnect as an upstream failure.
  **An earlier `catch (OperationCanceledException) when (ctx.RequestAborted.IsCancellationRequested)` arm
  now separates the two, and writes nothing.** The filter is the whole fix, not decoration: an upstream
  timeout arrives as the SAME exception type (`HttpClient.Timeout` raises `TaskCanceledException`, which
  derives from `OperationCanceledException`) and is a real gateway failure that must still answer 502.
  `ctx.RequestAborted` is the only signal that tells them apart.

- **The second site in the same handler was correct and is now signed.** The inner bare `catch` around
  writing the error response takes the cancellation deliberately: it is the last statement of a failed
  request, and the only thing it could do with an `OperationCanceledException` is write a second response to
  the same dead socket. It carries `#pragma warning disable OVERFIT048` with that reason. **A filter was the
  wrong tool there** - it would have to RETHROW on the client-gone case, which faults the request pipeline
  for a client that already left.

- **`OVERFIT048` re-measured as 0 after the three fixes** across `Anomalies`, `Server.AspNet`, `Cli` and
  `Tests`, which is why it is `error` and not `warning`. **Not pinned by a test:** neither the dispose path
  of `AlertEngine` nor the client-disconnect path of the handler has one, so the analyzer and the full suite
  are the only evidence. Suite after the fixes: 2878 passed, 0 failed, 289 skipped, 3167 executed.

- **22 analyzer tests, and one mutation per analyzer.** `Tests/Analyzers/SwallowedCancellationAnalyzerTests.cs`
  (8), `LostCauseAnalyzerTests.cs` (7) and `NullableDefaultAnalyzerTests.cs` (7). Each mutation removed the
  rule's central guard and made exactly the predicted arms fail; each file was restored byte-for-byte.
  **`OVERFIT049` has no unit test, and this is a gap, not an omission:** `AnalyzerHarness` carries no
  ASP.NET references and cannot supply `build_property.EnableAotAnalyzer`, so the probe build is the only
  evidence that rule works. Suite after the port: 2878 passed, 0 failed, 289 skipped, 3167 executed.

- **`AGENTS.md`** - the tool-neutral agent protocol, adapted from the same sibling repository. It is
  deliberately **not** imported into `CLAUDE.md`: Claude Code already reads `CLAUDE.md`, and two copies of
  one rule drift apart.

- **Not ported, with the reason.** `GB048` (controller-action token) and `GB049` (entity encapsulation) need
  MVC controllers and EF entities, and neither exists here. `GB053` (unread `Result`) needs a `Result` type,
  which this repository does not declare. `GB054`, `GB055` and `GB057` (logger category, unused injection,
  log line without the exception) have a surface of 3 files with `ILogger<>` and 9 log calls - too thin to
  pay for a rule.

### Fixed

- **Four methods rejected a destination span that was too SMALL and then used it WHOLE. Two of them returned
  wrong numbers through the public API.** `TensorPrimitives` requires only that a destination is large
  ENOUGH, so a write fills `source.Length` while a following reduction or in-place transform runs over
  `destination.Length`. The validation itself is correct and idiomatic — 59 places in `Sources/Main` raise a
  "too short" or "too small" error on a destination — and the defect appears only where the method
  then reduces or transforms the whole span. Found by
  sweeping all 1751 `.cs` files for the root cause after the first instance was fixed.

  - **`TensorMath.StableSoftmax` returned a distribution that did not sum to 1 when the output span was
    longer than the input.** Every element past the input length entered the denominator, and nothing threw.
    Ten logits into a freshly allocated 64-element buffer summed to **0.0349** instead of 1, because the 54
    trailing zeros each became `exp(0) == 1`. A reused buffer is worse: a tail of 9.0 drove one probability
    from 0.18862 to **8.4e-07**. The output still looked like a probability vector — every element
    positive and small — which is why it survived in a public method with no test.

    **It reached the product through one call site.** `InferenceEngine.Run` rejects an output span that is
    too small and ACCEPTS one that is too large, and `Sequential` hands the last module that span unsliced.
    Any caller passing an over-sized buffer to a softmax-terminated model got wrong probabilities. The two
    other callers were always safe: `SoftmaxActivation.Forward` slices per batch row, and
    `TensorMath.Attention` passes one span as both source and destination.

  - **`BoostedTreeModel.Predict` under `TreeObjective.Softmax` normalised over the whole destination.**
    `PredictRawMargins` writes only `NumGroups` elements, so an over-sized span left stale values past that
    point. They entered the denominator and were then overwritten. Measured on a three-group model with a
    larger span: the probabilities summed to **0.2788** instead of 1.

  - **`ResidualBlock.ForwardInference` applied ReLU to the whole destination**, overwriting memory past
    `input.Length` that the method does not own. The values it returned were correct.

  - **`Log1pNormalizer.ApplyReLuAndLog1P` is HARDENED, not fixed.** Both call sites pass exactly-sized spans
    and the method is private, so no caller can reach the fault today. It is sliced for the same reason as
    the rest.

- **Max-pool index maps stored the index as a `float` VALUE, which is exact for integers only to 2^24.**
  Past that an index could not round-trip, so the backward pass could route a gradient to the wrong input
  element. The index is now stored as an int32 bit pattern through `BitConverter.Int32BitsToSingle` and read
  back with `BitConverter.SingleToInt32Bits`, which is exact for every `int`. The buffer type and the public
  shapes are unchanged.

- **`OverfitParallel.For` and `ForDecode` could hand a body an INVERTED chunk (`Start > End`).** The chunk
  size rounds up, so when `(chunkCount - 1) * perChunk > totalWork` the trailing chunks start past the range
  end. Measured 2026-12-22: length 100 over 32 workers produced **6** such chunks, the first `[124, 100)`.
  A body shaped `for (i = start; i < end; i++)` no-ops on them, which is why the existing grid tests stayed
  green on that exact length for months — **a coverage probe cannot see a chunk that covers nothing.** A
  body that trusts `Start` does not survive: `SingleTokenProjectionKernel.cs:255` builds a span from the
  pair and throws on a negative length. Both starts are now clamped to the range end. `chunkCount` is
  deliberately NOT reduced, because it drives `_completion.Reset`, `_startSemaphore.Release` and
  `ExecuteChunk`.

- **`SoftmaxActivation.Forward` recorded no tape operation, so every parameter above a standalone softmax
  received a ZERO gradient and nothing said so.** The method computed the softmax correctly and returned a
  node carrying `input.RequiresGrad`, so the node reported itself as differentiable; it had no operation and
  no parent, so `graph.Backward` stopped there. A training run completed normally with the layers before the
  softmax frozen. Fixed by implementing the operation rather than refusing it, because the module exists for
  ONNX-imported models and a standalone `nn.Softmax(dim=-1)` final layer is exactly what someone fine-tunes:
  a new `OpCode.Softmax`, appended so no existing member's value moves, and `TensorMath.SoftmaxBackward` with
  the row-wise Jacobian-vector product `dx_i = y_i·(dy_i − Σ_j dy_j·y_j)`. Pinned by three arms and **two**
  mutations, because one arm cannot see this defect: removing the `Record` call fails the finite-difference
  and non-zero arms (the analytic gradient printed as exactly `0.0000E+000` at every index sampled) but
  satisfies the row-sum invariant vacuously, since a row of zeros sums to zero; dropping the `− dot` term
  instead fails the finite-difference and row-sum arms and passes the non-zero one.

- **Six GGUF tensor loads accepted a tensor SMALLER than the architecture expects and used the destination
  whole.** `GgufReader.LoadTensorAsF32` throws when the destination is shorter than the tensor and then
  slices the destination to the element count, so an oversized tensor is refused loudly while an undersized
  one passes silently and the tail of the destination keeps whatever it held — zeros for a fresh array,
  **recycled memory** for a `PooledBuffer<float>` taken with `clearMemory: false`. `LoadF32Vector`,
  `LoadRouter`, `LoadQ8Native`, `LoadQ4KNative` and `LoadQ6KNative` compared nothing; only `AllocAndLoad`
  did. All six now go through one `RequireElementCount` helper. **Verified against a real model, because the
  suite cannot:** every real-model test is `[ModelFact]`, which derives from `[LongFact]` and is skipped, so
  2851 green tests say nothing about this. `Gemma2_Loads_And_Generates_Coherent_English` was run against
  `gemma-2-2b-it-Q4_K_M.gguf` with the guard in place and **passed** — the Q4_K path is the riskiest one and
  it is the one proved. All eight callers of `AllocAndLoadResident` were read first to confirm they pass
  whole-tensor dimensions; Phi's fused `gate_up` does not take this path.

- **`ModelSerializer` never wrote or read `conv.Bias`.** A trained convolution bias was dropped on save and
  the loaded layer silently kept its zero initialisation — no exception, no short read, no size mismatch.
  The bias is now written only when present, so the file layout depends on the layer configuration the
  caller already supplies; a `useBias: false` file is byte-identical to before, and the only layout that
  changes belongs to files that were already being written without the bias they needed. The class is
  public but has **zero callers** in `Sources`, `Tests` and `Demo`.

- **`SkillOptimizer` recorded every ACCEPTED candidate as rejected as well, and handed it back to the
  editor.** The accept branch assigns `currentVal = candidateVal`, and the next statement re-tested
  `!(candidateVal > currentVal)` against the value it had just overwritten — always true. The accepted
  prompt was appended to `rejected`, which is passed straight to `editor.Propose`, so the optimiser told the
  editor not to propose the prompt it had just adopted. Replaced with a `continue`, not an `else`, because
  OVERFIT021 bans `else` outside `Tests`.

- **`LlamaLoRAAdapter.Save` used `File.OpenWrite`, which does not truncate.** Writing a smaller adapter over
  a larger one left the tail of the previous file in place. The reader stops after the recorded weight count
  and so loads correctly, which is why this survived: the damage is a file whose length, hash and checksum
  describe nothing that was written. Now `File.Create`.

- **The MP3 region-2 band lookup reached index 24 on a 23-entry table.** `region0` is a raw 4-bit side-info
  field (0–15) and `region1` a raw 3-bit one (0–7), so `region0 + region1 + 2` reaches **24** while every
  `SfBandLong` row holds 23 entries — a valid index of at most **22**. Indices 23 and 24 are reachable from a
  corrupt or crafted file and threw `IndexOutOfRangeException`. Only the raw-read path can do it: on the
  window-switching path `region0` is 7 or 8 and `region1` is `20 − region0`, which either reaches 22 exactly
  or makes `shortBlock` true, and the ternary then never evaluates the lookup. Clamped, matching the
  `big_values` clamp in the same method.

- **`Mp3Decoder.IntensityLong` and `IntensityShort` tested `isPos == 7` against a SIX-entry ratio table.**
  Position 7 is the illegal one in the specification, but `ScfSizeSlen1[14] = 4` makes `ReadBits(slen1)`
  yield 0–15, so 8–15 are reachable and indexed past the table. Both now test `>= 7`. `IntensityLong` is
  pinned: a joint-stereo frame with `mode_extension = 01` and `scalefac_compress = 14` reaches it, and
  reverting `>= 7` to `== 7` fails that test. **`IntensityShort` is fixed by the same reasoning but is NOT
  pinned** — reaching it needs a short-block frame (`window_switching_flag = 1`, `block_type = 2`), which the
  test file's frame builder does not construct.

- **Two `long` → `int` narrowings in `OnnxGraphImporter` were unchecked.** `SeedInitializerShapes` narrowed
  each initializer dimension with no test of any kind, so a crafted dimension wrapped silently and the
  initializer was registered with a shape it does not have; the graph-input path rejected a non-positive
  dimension but not one past `int.MaxValue`. The initializer path now refuses the model and the input path
  declines to seed the shape. **Not fixed, and reported rather than left silent:** `OnnxProtoParser.cs:389`
  and `:404` allocate a new array per element on the unpacked-field path and copy the whole previous array,
  which makes the parse quadratic in the number of unpacked values. That is a performance defect, not a
  correctness one, and this repository's own rule makes a performance change a hypothesis until measured —
  it needs a benchmark and a rewrite that does not alter parse semantics.

- **`WavReader` accepted a zero or negative sample rate and a negative channel count.** Both now raise
  `OverfitFormatException`. **`ContainedPath.Resolve` normalises path text only and does not resolve
  symbolic links**; that was examined in this pass and left unchanged.

### Changed

- **`TensorMath.StableSoftmax` now throws `ArgumentOutOfRangeException` instead of `ArgumentException` when
  the output span is too SMALL.** The slice raises it before `TensorPrimitives` is reached. There is no
  guard before the slice, and behaviour for a correctly sized span is unchanged. Code that catches the
  specific exception type must be updated; code that catches `ArgumentException` is unaffected, because
  `ArgumentOutOfRangeException` derives from it.

- **Three published package descriptions stated things the packages do not do, and were corrected.**
  `DevOnBike.Overfit.Server` described itself as built on `System.Net.HttpListener`; `new HttpListener`
  appears nowhere in `Sources`, and the package is a host-agnostic protocol layer with no HTTP listener in
  it. `DevOnBike.Overfit.Cli` advertised an `embed` verb that does not exist — embeddings are the
  `/v1/embeddings` endpoint of `serve --embed-model`. `DevOnBike.Overfit.Extensions.AI` advertised function
  calling; `Tools` and `ToolMode` are not mapped. These strings are what nuget.org shows, so they were
  corrected before the next push rather than after.

- **Five README files carried claims that the code contradicts.** The Whisper README listed two limits that
  are not real (no KV cache, MP3 unsupported) and one that is (a single 30-second window); the false two are
  gone and the true one is kept. `Sources/Main/README.md`, the published package README, was rebuilt against
  a directory census rather than from memory.

- **Centrally pinned NuGet versions were refreshed.** `Directory.Packages.props` holds **30** pins and
  carries the reason in a comment beside each deliberate hold. The split between raised and held was not
  recounted for this entry.

### Internal

- **OVERFIT044 now performs the `operator ==` check that its own documentation described and left to the
  reader.** `is null` bypasses a user-defined `operator ==`; `== null` calls it, so the rewrite the rule asks
  for is not behaviour-preserving on a type that declares one. The rule still reports every null pattern
  — the preference is unconditional — but where the operand's type declares one, the message now names
  the declaring type and gives `(object?)x == null` instead. Value types, `string`, the delegate types and a
  record's compiler-written operator are deliberately silent. Ported from the same rule in a sibling
  repository. `Sources/Analyzers` is `IsPackable=false`, so this changes nothing for a package consumer.

## [10.1.1] - 2026-08-27

**READ THIS BEFORE UPGRADING: this is a `PATCH` number on a release that BREAKS BINARY COMPATIBILITY, and
the two disagree on purpose.** The versioning policy at the top of this file reserves `PATCH` for
backwards-compatible work and bumps `MINOR` for a break. **The maintainer chose `10.1.1` over `10.2.0`
anyway, on 2026-08-27, and this paragraph is the record of that decision** — the policy requires a breaking
verdict to be recorded here, not resolved by picking a smaller number quietly.

**The evidence the decision was taken against.** `Scripts/api_compat_check.py` resolved **10.1.0** as the
latest package on nuget.org, compared this build against it and returned **BREAKING**, exit code 1, with
four blocking findings:

| symbol | change | consequence |
|---|---|---|
| `PersistentVectorStore..ctor` | 2 parameters → 3 | `MissingMethodException` |
| `PersistentVectorStore.Load` | 1 parameter → 2 | `MissingMethodException` |
| `OverfitParallel.For` | two overloads, parameter lists changed | `MissingMethodException` |

All four arrived through parameters **with default values**. That is the shape that hides: source callers
recompile unchanged, and the method they were originally compiled against no longer exists in metadata.

**What this costs a consumer.** A project that upgrades by recompiling is fine. A project that drops the
new assembly beside an unchanged compiled client — a plugin host, a deployed application patched in place —
gets a run-time failure and a `PATCH` number that told it not to expect one. **`10.1.1` will not warn
anybody, so this section is the only warning.**

**Publishing this build as 10.1.0 would have republished a breaking change under an existing number**,
which is the exact accident the comparator was written for after 2026-08-12/13. That part the number does
prevent.

**The date stamps the work, not the publish.** This section was stamped on 2026-08-27 with the tree
uncommitted and nothing pushed. `## [10.0.30] - 2026-07-05` higher in this file has the same ambiguity and
it is called out there; this note exists so nobody has to guess a second time.

**Those four findings are NOT the only breaks in this release.** The pooling change below moves behaviour
without moving a signature, so no tool reports it — read the `Breaking` section, not the table.

### Breaking

- **`CachedLlamaSession.Embed` and `OverfitClient.Embed` now pool the hidden state AFTER the final norm.
  Every embedding vector produced by an earlier version is in a different space and must be re-embedded.**
  They pooled the state BEFORE the final norm, which no reference implementation means by an embedding:
  HuggingFace's `last_hidden_state` and llama.cpp's `llama-embedding` both mean the post-norm state, and
  the final norm's per-channel gain is strongly anisotropic (Qwen3-Embedding-0.6B: -0.1196 to 15.3125), so
  the two are different directions rather than a rounding apart. Measured against llama.cpp reading the
  same quantised bytes, mean pooling moved from **0.83-0.89** to **0.9996-0.9999**; last-token pooling from
  **0.94** to **0.9995**.

  **The signature did not change, so `Scripts/api_compat_check.py` reports this clean and no tool will warn
  you.** This entry is the only record. Anything that stored a vector — a vector index, a RAG cache, a
  similarity threshold tuned by hand — must be rebuilt. The pre-norm vector is still available, unchanged,
  through `CachedLlamaSession.LastHiddenState`, which is what the logit-lens and PyTorch-parity paths want.

- **`PersistentVectorStore` file format version 1 → 2, and existing `.psp` caches are rejected on load.**
  The header now carries an embedding-space id supplied by the caller and compared on load; a mismatch
  throws `OverfitFormatException`. Without it a cache written before the change above reloads cleanly —
  same documents, same dimension, same source count, all four of the things the reload validated — and
  every query cosine is then computed between two different embedding spaces with nothing thrown and
  nothing logged. See [ADR 0003](docs/adr/0003-persisted-vector-store-embedding-space-identity.md). The
  ASP.NET RAG demo turns the throw into a logged rebuild, so an operator sees one warning and a re-index.

### Added

- **`GgufSentenceEmbedder`** — sentence embeddings from a decoder LM in a GGUF file, the counterpart to
  `SentenceEmbedder`, which is BERT/WordPiece by construction. `Embed` / `EmbedQuery` / `EmbedPassage`,
  pooling and retrieval prefixes, and a `ForQwen3Embedding` factory carrying Qwen's own published
  convention. See [ADR 0004](docs/adr/0004-gguf-decoder-lm-sentence-embedder-public-surface.md).

  **`FromGguf` defaults to `LastToken` pooling and `quantize:false`.** It defaulted to `Mean` before it was
  ever released. `LastToken` is what the file itself asks for — it sets `qwen3.pooling_type = 3` (LAST) —
  and what Qwen's own `1_Pooling/config.json` specifies.

  **`quantize:false` is the accurate setting, and that is the opposite of what an earlier draft of this
  entry said** (`XC-132`, settled 2026-08-27). At token position 0 the two `quantize` arms disagree at
  cosine 0.906-0.979, and llama.cpp cannot arbitrate: it quantises activations exactly as `quantize:true`
  does, so the two share one error and agree with each other to five decimals. A float64 reference over the
  same Q8_0 weights reproduces the `false` arm at cosine **1.000000** and sits **0.906-0.979** from the
  `true` arm. The cause is Q8 activation quantisation on a row where one channel carries 32x the RMS.
  **Pass `quantize: true` to save peak RAM — 1608 MB against 3270 MB on the 0.6B file — and know that it
  is a precision trade, not a free one.**

- **Qwen3-Embedding (0.6B/4B/8B) support**, validated on 0.6B against two independent references: cosine
  **0.9995** against llama.cpp on four texts including Polish, and the model card's own published
  similarity matrix reproduced to a worst deviation of **0.000988**. This is the first multilingual
  embedder the library supports — it uses the Qwen3 byte-level BPE vocabulary embedded in the GGUF, so it
  needs no SentencePiece tokenizer, which is what blocked every other multilingual embedder.

- **`GgufTokenizer.AddEosByDefault`** exposes the file's `tokenizer.ggml.add_eos_token` flag. Read here,
  applied by the embedder; `Encode` deliberately still does not honour it, because `Encode` is also the
  chat path's tokenizer and `ChatTemplate` already renders the model's own end markers.

- **`PersistentVectorStore.EmbeddingSpaceId`**, plus an optional constructor parameter and an optional
  `Load` parameter. Both default to empty; an empty id means "unknown" and does not match a non-empty one.

  **Source-compatible, BINARY-BREAKING — an earlier draft of this entry said "existing callers keep
  working", and that is true only of callers who recompile.** `Scripts/api_compat_check.py` classifies both
  members `BinaryBreaking` against the published 10.1.0: the constructor went from two parameters to three
  and `Load` from one to two, so an assembly compiled against 10.1.0 gets `MissingMethodException` at run
  time. **A default value does not prevent this** — it makes the call site compile again, and the method the
  old caller was compiled against no longer exists in metadata. Corrected 2026-08-27 after the comparator
  ran; nobody had run it against these members before.

## [10.1.0] - 2026-08-16

_The `gimli` branch, anomaly-guard track: two new detector families, a week of memory, thresholds the guard
calibrates for itself, and the operability layer that decides whether a customer keeps it after month one._

**`MINOR` per this file's own versioning policy, which bumps `MINOR` — not `MAJOR` — for a public break,
because `MAJOR` tracks the targeted .NET runtime.** This release carries **58 breaking changes** against
10.0.31, itemised under `### Removed` and `### Changed` below; the largest block is the whole
`DevOnBike.Overfit.Anomalies.*` namespace, which left the package in the 2026-08-05 assembly split and has
**no replacement package and no type forward**. They were found by `Scripts/api_compat_check.py` on
2026-08-13, eight days after the fact and only because a tool looked — the version had already been bumped
by hand for seven of them.

### Added

- **`LevelShiftDetector` — a step is not a trend, and no threshold makes it one.** Mann-Kendall's tau counts
  rank order, so a step scores ≈ 0.51 whatever its height: on one window shape a **2.5× step gave p = 0.0695
  and a 10× step scored *worse*, p = 0.0794** — both the wrong side of the gate, with the larger fault less
  visible. Theil-Sen recovered the slope perfectly well; significance is what failed, which rules out every
  repair that is merely a lower threshold. Splitting the window and rank-testing the halves separated every
  step at p ≤ 1.1e-3 and left a flat control alone (delta 0.19, p 0.92). It is the **only** family that
  catches a signal rising on every replica at once — peer comparison has no outlier when everybody moves
  together. Runs on the workload's aggregate, not per pod.
- **Silent-pod detection.** Every other family judges a time *series*, and a pod that never started has none:
  a replica stuck in `Pending` or `ImagePullBackOff` was invisible to the entire guard, and eleven healthy
  pods look identical to twelve where one never came up. Compares the cluster's own roster (`IPodRoster`,
  from kube-state-metrics via Prometheus) against who reported, requiring two consecutive silent cycles so a
  pod that is merely starting or terminating is not accused.
- **`MetricHistory` — cross-cycle memory, per workload, per hour of day, across seven days.** Keyed by
  **workload rather than pod**, because pod names do not survive a deployment and a per-pod baseline would
  reset exactly when "is the new version worse" became answerable. It supplies the trend and step families a
  seasonal expectation, **interpolated between hours rather than held flat**: a flat reference subtracts the
  level and leaves the slope, which is the false positive it exists to remove.
- **`FloorCalibrator` — the guard proposes its own absolute floors.** The first question about the absolute
  gates was always "what do I put here", and the honest answer was "only you can know" — true and useless.
  Fitted on one synthetic population and scored on a **held-out** one: **124 → 44 hand-reasoned → 29
  calibrated** false incidents a day, at identical detection. Where no floor is configured the learned one
  now applies automatically, because an absent floor means the gate is off and that measured at 209 false
  incidents a day. An explicit floor always wins, even a lower one.
- **`MaintenanceWindow` / `IMaintenanceCalendar`.** A deployment *is* a level shift and the step detector
  says so, about something the operator did five minutes ago. Declared windows suppress reporting **and
  learning** — folding a known-abnormal period into "what this cluster does when it is well" takes the one
  input certainly wrong and treats it as truth. Findings are flagged, never dropped.
- **`GuardTelemetry` + `/metrics` on the guard itself.** It only logged, so a stopped loop or failing
  queries produced no incidents — indistinguishable from a healthy cluster, the exact pathology the product
  exists to eliminate. Ten series; the load-bearing one is
  `overfit_guard_last_cycle_timestamp_seconds`, which makes `time() - … > 900` an alert anyone can write.
- **`overfit anomaly-discover`.** Hand-authoring the metric map does not work: the map for this project's own
  lab was written by the author of the system and still left **two channels of thirteen unbound**, reporting
  blind for hours. Proposes a mapping from what a cluster actually exports, by name and by **suffix shape**
  so a bespoke application matches too, and names every channel that will be blind. Ambiguous channels are
  reported and deliberately left out of the generated file — whether a 4xx is an error is a business
  decision, and a guess there is a guard confidently measuring the wrong thing.
- **Durable learned state** (`LearnedState`, `ILearnedStateStore`) on its own volume. Losing it does not
  cause duplicate notifications like losing incident state; it makes the guard quieter than it should be for
  a week, which is the failure mode that looks like success.
- **A recorded window of the live cluster** (`Tests/test_fixtures/lab/lab-window-healthy-12pod.csv`): 60
  minutes, twelve replicas, 241 scrapes, 12 of 13 channels at 100% coverage.
- **`SingleTokenProjectionKernel.ParallelWorkThresholdOverride`** — an additive public knob (`long?`, `null`
  keeps the existing `ParallelWorkThreshold` constant, so no behaviour changes for anyone who ignores it).
  It exists because the shipped constant is an absolute element count tuned on a 32-core desktop, and that
  is **the wrong unit on a phone**: measured 2026-08-14 on a Snapdragon 7s Gen 2, SmolLM2-135M's FFN matmuls
  are 576×1536 = **884,736** — 12% below the 1,000,000 bound — so every one of them took the sequential path
  and ran on the calling thread, 46% of decode wall time. Lowering the bound to 100,000 took that device
  from 8.7 to 10.1 tok/s. **The library default is unchanged on purpose**: the same lowering measured 1.2×
  to 2.9× *slower* on the 32-core box, where 32 workers split a matrix row into cache-line-sized pieces. So
  the value is a per-application decision, not a new default, and a rule that derives it from worker count
  and matrix shape is still open work. Full conditions, including a benchmark that did **not** reproduce,
  in `docs/measured-baselines.md`.

### Changed

- **Sessions created from one `CachedLlamaInferenceEngine` now throw `OverfitRuntimeException` when two of
  them decode concurrently, instead of silently corrupting both forward passes.** They share the engine's
  transformer scratch — only the `KeyValueCache` is per session — so overlapping decodes produced wrong
  logits for both, with no signal of any kind. The guard is an exclusive-use flag taken per synchronous
  entry to the shared stack and released in a `finally`, so an exception inside a decode cannot leave the
  engine refusing every later call. **Sequential and single-threaded interleaved use is unaffected**: a
  decode step is atomic with respect to the scratch, so two sessions taking turns produce exactly what each
  produces alone — measured on a real Qwen engine with two different prompts, tokens identical to each
  session run standalone. For concurrent streams create one engine per stream (what `overfit serve` does),
  or serialise around the shared engine (what the ASP.NET host does with its `SemaphoreSlim(1, 1)` gates).
  **`Scripts/api_compat_check.py` cannot see this change** — the public surface is unchanged and the
  behaviour is not, which is exactly the class of break an assembly comparator is blind to (`XC-58`).
- **Public signatures that changed shape since 10.0.31. Every one of these is a binary break**: a compiled
  caller fails with `MissingMethodException` even where the source still compiles. Five came from the
  `OVERFIT041` cancellation-token sweep, where the reorder was accepted deliberately because **no reorder
  can bind silently** — no displaced argument type converts to `CancellationToken`, so every external caller
  gets `CS1503`/`CS7036` rather than a quiet behaviour change.

  | member | change |
  |---|---|
  | `LanguageModels.OverfitClient.SendAsync` | `cancellationToken` moved ahead of the optional parameters; its default was removed |
  | `Evolutionary.Runtime.EvolutionRunner.Run` (both overloads) | same reorder; `cancellationToken` default removed |
  | `Redaction.IRedactionAuditSink.Record` | takes `in RedactionAuditEntry` instead of `RedactionAuditRecord` |
  | `Maths.PartialSort.SortIndices` | takes `Span<int>` instead of `int[]` |
  | `LanguageModels.Runtime.Q4KGemvKernel.GemmTiled512` | two parameters added |
  | `DeepLearning.CheckpointedModule` constructor | one parameter added |
  | `Audio.Tts.SyntheticSpeechMetadata.ForNow` | takes an `IClock` |

- `LanguageModels.Runtime.CachedLlamaSession.StreamGenerate` **removed** — superseded by the async
  streaming path.

- **Four new overloads that a recompile may bind to instead of the old ones**, which is a source-level risk
  rather than a defect and is listed because a consumer cannot see it coming:
  `Diagnostics.OverfitTelemetry.RecordTensorStorageCreated`, `…RecordTensorStorageDisposed`,
  `LanguageModels.Tokenizers.GgufTokenizer.Decode`, `…QwenTokenizer.Decode`. Whether any of them captures a
  real call site depends on consumer code no tool here can see.

### Removed

- **The feature-importance island in `Data` — seven public types, removed together because none of them
  could be used.** Gone from the public API of `DevOnBike.Overfit`:
  `DevOnBike.Overfit.Data.Contracts.FeatureImportanceReport`,
  `DevOnBike.Overfit.Data.Contracts.FeatureImportanceAnalyzerConfig`,
  `DevOnBike.Overfit.Data.Contracts.FeatureImportanceResult`,
  `DevOnBike.Overfit.Data.Contracts.FeatureImportanceVerdict`,
  `DevOnBike.Overfit.Data.Abstractions.IFeatureNameProvider`,
  `DevOnBike.Overfit.Data.Features.IndexedFeatureNameProvider` and
  `DevOnBike.Overfit.Data.Features.CustomFeatureNameProvider`, together with the commented-out
  `FeatureImportanceAnalyzer.cs` they served. The `Data/Features/` directory is now empty and is gone with
  them.

  **`FeatureImportanceResult` and `FeatureImportanceVerdict` were reachable only from
  `FeatureImportanceReport`**, which went with the first five: `Result` appeared solely as the element type
  of `Report`'s four collections, and `Verdict` solely in `Report` and in `Result`'s own `Verdict` property.
  Once `Report` was deleted the two referenced each other and nothing else, so leaving them would have
  reproduced the defect this removal exists to close — a live public type in a shipped package that nothing
  can reach.

  **Nothing could have consumed them meaningfully.** The analyser was commented out on 2026-04-16
  (`49d1e68`) after its only subject, `AnomalyAutoencoder`, was deleted five days earlier on 2026-04-11
  (`d07ddc0`) — so these types have spent four months shipping a configuration object for an analyser that
  does not exist, and a report type describing results nothing can produce. Resolved semantically rather
  than by grep before removal: `FeatureImportanceReport`, `FeatureImportanceAnalyzerConfig` and
  `CustomFeatureNameProvider` had **0** references; `IFeatureNameProvider` had **2**, both its own
  implementations; `IndexedFeatureNameProvider` had **1**, a `<see cref>` inside that interface's own
  documentation; `FeatureImportanceResult` had **4** and `FeatureImportanceVerdict` **4**, every one of
  them inside the island's own two files. A closed island, referenced only by itself.

  **`FeatureImportance` — the struct in `Data/Contracts/FeatureImportance.cs` — is NOT removed and is not
  part of this.** It is one character from `FeatureImportanceResult`, it is a different type with a
  different purpose, and it is live: `Statistical/GlobalShapAnalyzer.AnalyzeImportance` returns
  `List<FeatureImportance>`. Named here because the two are easy to confuse when reading a removal list.

  **This is a breaking change for any external consumer that referenced these names**, which is why it is
  recorded here rather than treated as tidying. **Checked against nuget.org on 2026-08-12, not assumed**:
  `DevOnBike.Overfit` is published with 27 versions (10.0.4 through 10.0.31) and all seven types are
  present in the shipped `lib/net10.0/DevOnBike.Overfit.dll` of **10.0.31**, the current latest — while
  the first published version, 10.0.4, contains none of them. So they have been in the public surface of
  every recent release, and this removal is breaking in fact rather than in principle.

  **Consequence for the next release, per this file's own versioning policy** (*"`MINOR` is bumped for any
  breaking change to the public API surface"*): the next published version is **10.1.0**, not 10.0.32.
  `Directory.Build.props` read `10.0.31` — exactly the last published version — so a build and push without
  a deliberate bump would have republished a breaking change under a number already on nuget.org. **Bumped
  to `10.1.0` (`Version` and `FileVersion`) on 2026-08-12 as part of this change**, because nothing in the
  build enforces it and the two edits belong in the same commit as the removal that requires them.

  **What the check does NOT establish**: whether anyone actually consumes these types. Total downloads are
  3,375 spread evenly at roughly 150 per version, including versions published within the hour, which is
  the signature of mirrors and automated feeds rather than of adoption. The download counter cannot answer
  it and is not treated here as if it could.

  Not a deprecation and not a move: feature importance for the learned anomaly family, if it is wanted,
  is new work in `Sources/Anomalies` (`Main.csproj` has no `ProjectReference` and cannot see
  `MetricSnapshot`), and is a separate decision.

- **The entire `DevOnBike.Overfit.Anomalies.*` surface — 35 public types — is no longer in this package.**
  It moved to a separate `Sources/Anomalies` assembly in the 2026-08-05 split, and that assembly is
  deliberately **not published**: the anomaly guard ships as a container image, and a NuGet package would
  be a promise about a surface nobody designed for external use. The reason is recorded in
  `Anomalies.csproj` itself.

  **There is no replacement package and no type forward.** A consumer that referenced any of these names
  from 10.0.31 cannot get them back by taking a different package — the code is in this repository under
  AGPL, and the guard is consumed as an image or built from source. Gone from the package:

  - `Anomalies.Monitoring` (13): `Abstractions.IMetricSource`, `Abstractions.IRawMetricSource`,
    `Contracts.DataCenter`, `Contracts.MetricIndex`, `Contracts.MetricSnapshot`, `Contracts.PodKey`,
    `Contracts.PrometheusHistoricalSourceConfig`, `Contracts.PrometheusMetricSourceConfig`,
    `Contracts.RawMetricSeries`, `Contracts.RawSample`, `HistoricalCsvLoader`,
    `PrometheusHistoricalSource`, `PrometheusMetricSource`
  - `Anomalies.Alerting` (5): `Abstractions.IAlertSink`, `AlertEngine`, `Contracts.AlertEngineConfig`,
    `Contracts.AlertEvent`, `Contracts.AlertSeverity`
  - `Anomalies.Neuro` (5): `AnomalyFitness`, `AnomalyFitnessOptions`, `AnomalyMlp`, `AnomalyObjective`,
    `AnomalyPopulationEvaluator`
  - `Anomalies.Training` (4): `GptTrainingConfig`, `OfflineTrainingJob`, `OfflineTrainingResult`,
    `TrainingProgress`
  - `Anomalies.Gpt` (3): `AnomalyScore`, `GptAnomalyDetector`, `MetricTokenizer`
  - `Anomalies.Adaptive` (2): `AdaptiveAnomalyMonitor`, `AdaptivePolicy`
  - `Anomalies.Live` (2): `LiveMonitoringOptions`, `LiveMonitoringPipeline`
  - `Anomalies.Baseline` (1): `EwmaAnomalyDetector`

  **Recorded here on 2026-08-13, eight days after the fact, and only because a tool found it.** The split
  changed the published surface and nothing said so; the API-compatibility gate added the same day compares
  a build against the last published package and reported **58 blocking findings against 10.0.31** where the
  notes recorded 7. That gap is the reason the gate exists, and it is why the entries below — all of them
  real breaks that had also gone unrecorded — appear in this release rather than in the ones that made them.

### Fixed

_2026-08-02 — the six defects a code review found on paths no measurement exercises, plus eighteen from
five `overfit-find-bugs-game` hunts. Everything below was verified by test; the kernel change was verified
by parity, benchmark and an end-to-end generation on a real model._

- **A race in the decode spin-pool could run one dispatch's body against another's context — and, more
  quietly, return a partially computed token.** `OverfitParallel.ForDecode` had workers claim a chunk index
  with a bare `Interlocked.Increment` after observing a fresh generation. A worker descheduled between the
  two could resume *after* its dispatch had completed, released the gate and been replaced by the next one,
  which rewrites the descriptor array wholesale — so the straggler indexed into descriptors being
  overwritten and could pair a `Body` from one dispatch with a `Context` from another. Observed 2026-08-14
  as a `DivideByZeroException` with an FFN dispatch frame beneath an attention body. **The silent
  consequence was the worse one**: its extra decrement of the shared completion counter let a *later*
  dispatch stop waiting early and return a partially written output buffer, with no exception at all.
  The generation, the chunk count and the next index now occupy one 64-bit word claimed by a single
  compare-and-swap, so a claim that loses its generation takes nothing — a failed check must not consume an
  index, or the chunk it burned would never run and the dispatcher would wait for a completion that never
  arrives. (The first version of this fix packed only the generation and the index, leaving the count in a
  separate field; that left a narrower window of the same defect and is recorded below as `XC-50`.) **This affected
  the default configuration on every non-Android platform** (the pool is on by default; Android already
  disables it). Confirmed by two `[LongFact]` diagnostics going green, one of which —
  `PrefillCallCountTests` — had been dismissed as a test-precision defect and was in fact counting the
  duplicate executions this race produced.
- **The decode pool's park protocol could leak wake tokens.** Workers registered in a parked count and the
  dispatcher released exactly that many semaphore tokens; a worker that registered, then saw the generation
  move and skipped its wait, left its token behind for ever, and a surplus token makes the *next* park
  return immediately. Replaced with a `Monitor` wait on the generation predicate, which cannot leak: a
  surplus pulse costs one re-check and a missed one is impossible, because the dispatcher publishes the
  generation and pulses under the same lock. **Stated honestly: the benefit is un-quantified.** The test
  that would show it (`DecodePoolIdleBurnTests`) measures process-wide CPU and is confounded by its
  neighbours in a 52-test process — filed as `TG-T13`. The leak is real by inspection; its cost is not
  measured.

- **Escaping in the three learned-state stores did not round-trip, and the same defect was in all
  three.** *(2026-08-04.)* Each carried a private `Escape`/`Unescape` pair built from sequential
  `string.Replace` calls, and a chain of replacements is not a decoder: a later pass re-reads what an
  earlier one emitted. A custom channel named `a\hb` — literal backslash, then `h` — escaped to `a\\hb`
  and decoded to `a\#b`, so the calibration reattached under a name the operator never configured. Tab and
  newline corrupt the same way in the label and suppression stores. One implementation now
  (`LearnedStateText`), decoding in a single left-to-right pass, escaping `#` as well so a name or an
  operator's typed reason cannot forge a `### labels` section boundary. Found by review, not by the
  round-trip test that already existed — that test used `myapp_queue_depth`, which needs no escaping.

- **`checked` on the tensor shape types was added and then reverted, and the measurement is why.**
  *(Added 2026-08-03, reverted 2026-08-04.)* Five unchecked dimension products were fixed together as one
  defect; they were two. `GgufTensorInfo.ElementCount`, `OnnxTensor.ElementCount` and the ONNX graph
  importer multiply numbers **read out of a model file**, where a wrapped product is small, positive and
  plausible enough to pass a later shape check and load silently wrong weights — those stay checked.
  `TensorShape.Size`, `TensorStrides.Contiguous` and `TensorView.Reshape` multiply dimensions **from the
  caller's own code**, where overflowing an `int` means asking for an 8.6 GB tensor. Measured at ~0.11 ns
  per call (1.34x a sub-nanosecond property); end-to-end an A/B over a full small-CNN forward+backward
  moved two of six arms the wrong way by up to 18%, which is that benchmark's own spread, and the
  arithmetic bound is ~0.1%. Reverted for having no benefit at that layer rather than for the cost — and
  because `checked` evaluates left to right, so a shape with large leading dimensions and a trailing zero
  threw despite a correct result of zero.

- **The step detector could not report anything, for any fault, once the guard had calibrated itself.**
  *(2026-08-03. Two defects, stacked, the second hidden by the first.)* The level-shift gate was fed
  `MinAbsoluteTrendChange`, a floor accumulated from a Theil-Sen slope fitted to each pod **individually**,
  and applied it to a step in the **cross-pod common component** — a median over twelve replicas, roughly
  √N less scattered. On CPU that landed near 1.5× the signal's own level. Underneath it, `FloorCalibrator`
  observed each window at the *top* of the cycle and invalidates its proposal cache, so every gate below
  read a floor already containing the window it was judging; with the proposal set from the maximum times a
  1.25 margin, the floor was never below 1.25× the gated quantity and the gate could never fire. The first
  defect hid the second by making the relationship inexact.

  The gate now has `IAbsoluteFloorSource.MinAbsoluteLevelShift` with its own accumulator, fed by
  `LevelShiftDetector.StepSize` — the same function the gate compares against — and calibration runs after
  the detectors. **Measured on one synthetic population, both arms in one script:** detection went from 8
  of 10 injected faults to **10 of 10**, the cluster-wide leak from 15 minutes to 5, latency 3× from 5
  minutes to 0, and the no-fault control opened **one** incident before and one after. State files written
  in the four-column format still load; the new accumulator starts empty and relearns.

- **Restoring more incidents than `MaxOpenIncidents` could hand out an identifier that was still in use.**
  *(2026-08-03.)* `IncidentTracker.Restore` ended its loop on the capacity bound, so saved records beyond
  the cap were never read and never advanced the counter — and the incidents holding those identifiers are
  fresh and still open, so the number is reused while somebody is looking at the original. The loop now
  visits every record and advances the counter ahead of both filters. `Truncated` counts capacity refusals
  only; stale records are not truncation, and reporting them as such sent an operator to raise a limit that
  was not the constraint. The morning of 2026-08-02 fixed the staleness half of this and the entry
  describing it claimed both.

- **A durable store that could not be written said so to nobody.** *(2026-08-03.)* `FileIncidentStore` had
  recorded `LastError` since it was written, the guard holds `IIncidentStore`, and the interface had no such
  member — so the field could not be read and `GuardTelemetry.StateWriteFailed()` was called from nowhere in
  the tree. Every piece existed and none was connected, while `overfit_guard_state_failures_total` was
  exported and could never increment: a monitoring series that lies, which is the exact pathology this
  subsystem exists to remove. `LastError` is now on the interface, `AnomalyGuard.StateError` is set after
  both loads at construction and both saves each cycle, the counter increments, and the ASP.NET host logs a
  warning every cycle it persists. **An earlier entry in this file claimed this had shipped when none of it
  had**; that entry was removed on 2026-08-02 and this one is pinned by `GuardStateFailureTests`, four tests
  that fail without the wiring.

- **The guard's workload could be empty, and two things failed silently on it.** A maintenance window scoped
  to a named workload could never match — the operator declared a window for their rollout and got paged
  during it anyway — and the incident tracker's subject key collapsed to `"namespace/"`, so a memory
  incident that closed and a CPU incident that opened were reported as one continuing problem. The lab's own
  logs carried the evidence for weeks as `Anomaly incident in lab/:` with nothing after the slash. The
  workload is now configurable, **derived from topology** when it is not configured, and the combination that
  cannot work — a workload-scoped window, no workload, no topology — is refused at construction.
- **Custom metric channels were never calibrated.** Their floors defaulted to zero, zero means the gate is
  off, and nothing ever proposed a value: the one part of the configuration a customer is most likely to own
  started in the state measured at 209 false incidents a day. `FloorCalibrator` now keeps name-keyed
  accumulators, `IAbsoluteFloorSource` answers for a signal name, and the custom paths route through it.
- **`DecomposeCommonMode` switched off the seasonal baseline as a side effect.** Turning off the
  decomposition — which the test suite itself does — silently discarded a week of learning, and nothing in
  the option's name suggests it.
- **`IncidentTracker.Restore` could hand out an identifier twice**, because it advanced its counter only for
  the incidents it adopted; one dropped for age or by `MaxOpenIncidents` left its number free. Truncation is
  now reported rather than looking like "there were only that many".
- **The silent-pod check trusted a roster nobody had refreshed.** A failed topology refresh keeps the
  previous snapshot on purpose, which is right for grouping and wrong here: a pod deleted during the outage
  is still on the list, stops reporting because it no longer exists, and is accused after two cycles.
  `IPodRoster.LastRefreshed` and `MaxRosterAge` let the check stand down instead.
- **A cluster-wide event could discard its own cycle.** `IncidentPipeline` threw once the grouping bound was
  reached, so the largest event the guard had ever seen produced no incident at all. It now sheds the
  overflow and counts it in `Dropped`.
- **`FastRandomForest` never split its data.** It computed a feature and a threshold, then handed the
  identical unpartitioned rows to both children — so every leaf averaged the whole target column, every tree
  returned a constant, and the importance scores that `BorutaSelectionLayer` and `ShapSelectionLayer`
  consume were a tally of random draws. Because the row count never shrank, the `rows < 2` stop could never
  fire either: every tree was a **complete** binary tree, which at the `maxDepth` the constructor accepts is
  over two billion nodes regardless of dataset size.
- **`LstmCell.Save` and `Load` were empty method bodies** — not incomplete, `{ }` — and `LstmLayer`,
  `LstmAutoencoder` and `Crnn` all delegate through them. A trained CRNN saved and reloaded came back with
  its convolutions, norms and classifier intact and its recurrent core at random initialisation. Nothing
  threw and the model reported as loaded.
- **`DepthwiseConv2DLayer.Load` desynchronised the stream** when the file carried a bias section and the
  layer was built without one: it consumed the flag and skipped the floats, misaligning every read after it.
- **The synthetic-speech marker was optional where it mattered.** `WavAudioSink` wrote an unmarked file when
  the metadata argument was omitted, so any new caller got unmarked audio by default — the wrong direction
  for a default to fail in on a voice-cloning path. Omission now marks; unmarked output requires naming
  `SyntheticSpeechMetadata.Unmarked` at the call site. The server's `response_format=pcm` reply has no
  container to carry the marker and now carries it on the media type instead.
- **Two parsers trusted a length from inside a validated envelope.** `Mp3Decoder` used the raw 9-bit
  `big_values` field unclamped against a 576-entry buffer, so a corrupt MP3 took the process down;
  `WavReader` accepted a negative chunk size as a raw `ArgumentOutOfRangeException` and, worse, **silently
  truncated** the audio when a chunk claimed more than the file held.
- **`CachedLlamaSession.Embed` returned the wrong vector for `EmbeddingPooling.Cls`** — the last token
  instead of the first. Correct dimension, correctly normalised, nothing thrown, just worse similarities.
- **AVX-512 was inert on the banded Q4_K prefill.** `TiledBandChunk` had no dispatch branch while its three
  siblings all had one. Measured after wiring it up: **1.15–1.17× on `ffn_gate_up`, 1.05–1.06× on
  `attn_qo`, a tie on `ffn_down` and `llama_ref`**, with the untouched arms flat as canaries. The banded
  path is off by default, so this speeds an opt-in path rather than the shipped one.
- **`Q4KWeight.EnsureRepacked` built its cache without synchronisation** while one weight set is shared
  across concurrently created sessions by design; a `ReadOnlyMemory<byte>?` cannot be published atomically.
- **`GenerationalGeneticAlgorithm.Tell` could rank an uninitialised population** — a `PooledBuffer<float>`
  taken with `clearMemory: false`, so leftover pool contents rather than zeros — and store the winner as the
  best genome.
- **`GridEliteArchive` filed a NaN descriptor into cell 0**, because `value < min || value > max` is false
  for NaN in both directions.
- **`CenteredRankFitnessShaper` threw when the population shrank**, contradicting its own promise of a
  monotonically growing reuse buffer. `PartialSort.SortIndices` now takes a `Span<int>`.
- **`ConstantColumnFilterLayer`'s strictest setting was a no-op** — at `minUniqueRatio = 1.0` no column could
  clear the bar, so the filter turned itself off entirely and left the constant columns that make a later
  scaler divide by zero.
- **`BorutaSelectionLayer` re-selected on every call**, unlike every sibling in `Prepare/`, so a second call
  could leave later layers holding column indices that no longer refer to the same columns.
- **`CheckpointedModule` accepted a segment it cannot recompute.** A checkpointed segment runs twice, and
  dropout draws from an unseeded generator, so the backward recomputation would use a different mask than
  the forward pass did — wrong gradients, no error. Refused unless explicitly allowed.
- **`TabularToTensorConverter` could not persist its category ordering**, so re-fitting at inference
  produced one-hot columns of the right width in the wrong order. Shapes agreed and nothing threw.
- **`IEvolutionCheckpoint`'s documentation said the opposite of what every implementation does** about RNG
  state and resume reproducibility — the direction that costs work, since it would send a reader off to
  build determinism the implementations already had.

- **A replica at Cliff's delta 1.00 and a 190% gap was never named.** `PeerGroupOutlierDetector` read
  "somebody above and somebody below" as an ambiguous group, so two ordinary replicas sitting ~10% *under*
  the group vetoed one running at 2.5× the CPU of its peers. It now resolves the group when one side dwarfs
  the other, comparing **absolute** gaps — a relative gap is asymmetric by construction (900 against 100 is
  +800%, 100 against 900 is −89%) and comparing by proportion would resolve exactly the groups that must
  stay ambiguous. Measured: the injected fault went from 1 cycle detected to 33, at **zero** cost in false
  positives.
- **A memory-trend gate that could not fire.** A 256 MiB floor measured on a population whose pods carry
  1.23 GB was carried to a lab whose pods carry 43 MB — 246× the calibrated value and six times the whole
  signal. The gate meant to catch a memory leak was switched off, silently, and would have stayed off
  through a real one.
- **The step detector was gated on the peer floor.** It borrowed `MinAbsoluteGap` on the argument that both
  gates ask "how large a difference matters". Four hours on the lab said otherwise: for the gen-2 heap the
  peer floor calibrates to 0.64 MB and the trend floor to 4.23 MB — six times apart, because a GC sawtooth
  moves a heap far more across a window than two replicas differ at any instant. At the peer floor it fired
  about twice an hour on a healthy cluster and became the largest remaining false-positive source.
- **`FloorCalibrator` grew without bound** — one value per pod per metric per cycle for the life of the
  process, about a million doubles across a shadow week on twelve replicas and eight million on a hundred.
  Now a bounded, deterministically decimated sample with an **exact** maximum, which is the statistic a floor
  is actually derived from.
- **A counted event must never have its floor fitted from data.** The calibrator proposed a
  `ContainerRestarts` floor of **1.25** — arithmetically correct, since pods there restart about once a day,
  and it would have made a single restart permanently unreportable.

### Performance

- **Guard cycle allocations cut 23×** — 7.41 MB → 328 KB per cycle at four replicas, 22.15 MB → 7.83 MB at
  two hundred, with the Gen0 column falling from 141 collections per operation to none
  (`AnomalyGuardScaleBenchmark`, `MemoryDiagnoser`). Two causes. The dominant one ignored pod count entirely,
  which is what gave it away — a cost that ignores the size of the cluster is not doing work about the
  cluster: the floor lookup recomputed the whole calibration **39 times a cycle**, sorting up to a thousand
  values per signal per statistic, for an answer that cannot change within a cycle. The second was two
  copies of every series per pod per signal, made whether or not anything came of them; the detectors now
  read the window's own storage and a copy is taken only when a finding is actually recorded.

### Measured and NOT shipped

- **Work-adjusted trend for load-sensitive signals.** The trend family follows traffic (lab CPU drift
  correlates with traffic at **+1.00**), and dividing by work or fitting an affine cost were the candidates.
  The first attempt to measure it was **vacuous** — scored on the generator, every arm returned zero false
  trends, because the generator does not contain the phenomenon. On the recorded cluster window: 15 false
  trends raw against 11 for both repairs, with Poisson intervals that overlap and windows that overlap by
  75%, so the effect does not clear its own noise; and the affine fit was **indistinguishable from plain
  division** on the only real data available. Details and what would settle it in `ROADMAP.md`.

### Known limitation

- **Sessions created from one `CachedLlamaInferenceEngine` share the engine's transformer scratch and must
  not decode concurrently.** Only the `KeyValueCache` is per session; the one `CachedGptStack` built by the
  engine is handed to every session `CreateSession` returns — which is what makes the sharing invisible. Two
  sessions of one engine decoding at the same time corrupt **both** forward passes, silently, with no
  exception **until this release** — see `Changed`. Sequential use and interleaving on a single thread are
  unaffected. For concurrent streams, create one engine per stream (what `overfit serve` does), or serialise
  around the shared engine (what the ASP.NET host does with its `SemaphoreSlim(1, 1)` gates). **The sharing
  is pre-existing in every published version, not new in 10.1.0** — what is new is that it is written down
  and now refused: the XML doc shipped in the package said *"Thread-safety: one session per thread"*, which
  named the shape that corrupts. Nothing in this repository decodes two sessions of one engine concurrently.
  **What remains a limitation is the sharing itself**: `session.LastHiddenState` and the engine's
  interpretability readers still answer about the most recent decode through the engine, **by whichever
  session made it**, and giving each session its own stack is deferred behind the scratch right-sizing in
  `XC-60`.

## [10.0.30] - 2026-07-05

_The `frodo` branch: an on-device Android chat app, an advanced sampler suite, offline prefill acceleration, a local skill-eval harness, a `dotnet new` template + Microsoft.Extensions.AI drop-in, and CI-guard hardening._

### Added

- **OverThink — an on-device Android chat app** (`Demo/OverfitChatApp`). A native .NET-for-Android build runs a GGUF model **entirely on the phone**: streaming tokens, an animated mesh-gradient UI, a GGUF file-picker, a ⚙ "Response style" preset dialog (Precise / Balanced / Creative, each with the DRY anti-loop on), and a 30 s idle model-unload. Fully offline — nothing leaves the device. ~3.8 tok/s for a 0.5B Q4_K on a mid-range phone. The on-device decode work is documented as an honest negative in `Demo/OverfitChatApp/README.md`: Mono's ARM runtime has no SIMD intrinsics, so decode is **dequant-bound, not dot-bound** — a correct (QEMU + self-test-validated) NEON SDOT kernel does *not* move tok/s, AOT buys ~20%, and the remaining gap to llama.cpp is the managed-mobile tax, not a missing kernel.
- **Full sampler suite** (`SamplingPipeline`, composable/opt-in): **top-nσ** (scale-adaptive `max − n·σ` logit truncation), **locally-typical** (entropy-matched surprise), **XTC** (exclude-top-choices), **Mirostat v1/v2** (stateful μ feedback), and **DRY** (Don't-Repeat-Yourself, Z-algorithm over the recent window). `top-nσ` and `locally-typical` are also on the zero-alloc `TokenSampler` / `SamplingOptions` hot path (`WithTopNSigma`, `WithTypicalP`) and the `overfit chat` CLI (`--top-n-sigma`, `--typical-p`). **DRY is wired into the decode engine** (`CachedLlamaSession`) with a rolling generated-token history + reusable Z-scratch (zero per-token allocation): it penalises would-be verbatim repetitions on the logits **before** sampling, so it breaks generation loops **even under greedy decode** — the single biggest output-quality lever for the small models that run on-device. Gates: `SamplerSuiteTests`, `TokenSamplerTruncatorTests`.
- **`overfit repack`** — offline Q4_K weight-repack CLI (see Performance).
- **Local skill-eval harness** (`Sources/Main/LanguageModels/Skills/Evaluation/`) — `SkillEvaluator` + `OverfitSkillRunner` run an agent skill/prompt **ON vs OFF** on a local model (deterministic greedy/seed, zero API cost), graded by a `CheckRegistry` of model-free predicates plus a schema-locked `RubricGrader`, and reported as pass-rate + ON/OFF **lift** + trigger accuracy — a reproducible prompt-regression gate. A first `SkillOptimizer` selects prompt variants on that score. Docs: `docs/skill-eval.md`.
- **`dotnet new overfit-chat` project template + Microsoft.Extensions.AI drop-in.** A new `DevOnBike.Overfit.Templates` package scaffolds a complete Minimal API streaming-chat app over a local GGUF in ~60 seconds. The whole wiring is two lines — `OverfitClient.LoadGguf(path)` → `builder.Services.AddChatClient(overfit.AsChatClient())` — so a local model is a drop-in `IChatClient` for the official .NET AI template and Semantic Kernel (no Ollama, no Docker, no cloud key). Guide: `docs/microsoft-extensions-ai.md`.
- **Adam checkpoint/restore** (`AdamCheckpointTests`) — moment (m/v) state save + resume for interrupted CPU fine-tunes.
- **Whisper long-audio windowing** (`WhisperTrimWindowTests`) — trim-window handling past the 30 s encoder frame.

### Performance

- **Offline Q4_K prefill repack (`overfit repack`) → ~1.6× faster time-to-first-token at zero extra RAM.** A register-tiled Q4_K prefill GEMM (`Q4KGemvKernel.GemmTiled`, tinyBLAS-style `block_q4_Kx8`, AVX2/FMA) decodes each super-block once and reuses it across a tile of columns — measured **2.76× single-thread / 3.80× parallel** on the projection GEMM and **~1.61× end-to-end prefill** (Amdahl-capped: it accelerates the Q4_K FFN only; decode stays on the DRAM-bound weight-stationary path). `overfit repack <model.gguf>` writes a `<model>.repack` sidecar in the tiled layout; the loader memory-maps it and enables the tiled path **by default at zero heap cost**. The sidecar bytes are byte-identical to the runtime repack, so output is unchanged. ARM-safe (the tiled path is AVX2-gated; a sidecar on ARM transparently falls back). Gates: `Q4KTiledGemmParityTests`, `RepackedWeightsFileTests`, `RepackedSidecarEngineE2ETests`, `BatchedQuantProjectionTiledDispatchTests`.
- **top-p / locally-typical sampling now partial-sorts.** The nucleus/typical set is tiny, so a size-k min-heap partial sort (O(V·log k)) replaces the full O(V·log V) vocabulary sort, with an exact full-sort fallback. On a peaked decode distribution this cut the sampler's share of a decode step from ~50–60% to a few percent (~20× on the sort itself). Exact-result and parity-pinned (`TopPTypicalPartialSortParityTests`); measured on the real model (`TypicalPRealModelDecodeTests`).

### Fixed

- **Native-AOT `aot-guard` CI job is green under BannedApiAnalyzers 5.6.0.** The AOT publish's blunt `TreatWarningsAsErrors=true` was promoting the project's own advisory analyzers — ~1000 `OVERFIT*` perf *suggestions* and `RS0030` on System.Text.Json's **generated** serializer context — to errors, none of them Native-AOT-safety signals. Exempted them centrally via `<WarningsNotAsErrors>` in `Directory.Build.props`, so only the framework `IL2026` / `IL3050` / `IL31xx` trim/AOT diagnostics stay fatal (which is the guard's actual purpose).
- **`analyzer-guard` CI job is green.** An `.editorconfig` `[**/obj/**]` section had been placed mid-file, silently scoping every rule after it — CA2014, `IDISP*`, and **all** OVERFIT severities including `OVERFIT008 = error` — to `obj/` files only. `OVERFIT008` therefore fell back to a warning on real code, so the guard's deliberate-violation tripwire stopped failing the build. Moved the generated-code section to the end of `.editorconfig` so it wins RS0030 for `obj/` without hijacking the global `[*.cs]` block.

### Changed

- **`AotSmokeTest` moved from `Sources/` to `Tests/AotSmokeTest`** — it is a Native-AOT-publish CI harness, not shipped source. The xUnit `Tests` project excludes it from its compile glob; CI, the solution, and the AOT docs were updated to the new path.
- Repo-root planning docs (`ideas.md`, `launch-copy.md`, `overfit_perf_decode_analysis.md`) moved under `docs/`.

## [10.0.25] - 2026-06-12

### Added

- **In-repo Roslyn performance analyzer suite (`Sources/Analyzers`, 10 rules `OVERFIT001`–`009` + `015`)** — the third guard layer next to `BannedSymbols.txt` and the MSBuild structural guards, wired into `Main.csproj` only (tests/benchmarks stay free). Per-call allocation rules (heap/jagged arrays, boxing, capturing closures + instance method groups, interface-typed `foreach`, string building, expanded `params`, `.ToArray()`), plus two convention rules: raw `Parallel.For/ForEach/Invoke` → suppress-aware `OverfitParallel` (a suppress leak measured 1.8× slower inside data-parallel replicas) and direct intrinsics `IsSupported` → the `CpuFeatures` facade. **Severity ladder** in `.editorconfig`: `suggestion` = known debt, `warning` = fix before finishing the feature (hot dirs), **`error` = never merges** (008/015 repo-wide; 001/002/009 in `Kernels/`+`Intrinsics/`). The introduction triage resolved all 45 findings deliberately (13 migrations to `OverfitParallel`, 4 pooled-buffer fixes incl. BatchNorm backward, 4 justified `#pragma`s, rationale-documented downgrades for the CTC family) — **the build sits at 0 warnings**, so a warning means something again. **CI `analyzer-guard` job (guard-of-the-guard)**: drops a deliberate violation into Main and REQUIRES the build to fail with `OVERFIT008` — because a `Microsoft.CodeAnalysis.CSharp` reference newer than the SDK compiler silently disables the whole analyzer (CS9057) while the build stays green (happened for real on a 4.14→5.3 bump vs the SDK's Roslyn 5.0; pinned to 5.0.0 with the verification procedure in `Directory.Packages.props`). `BannedSymbols.txt` +3: `Buffer.BlockCopy` (measured slowest copy variant; both Main sites migrated to `Span.CopyTo`), `string.Intern` (global-table lock contention), `ReaderWriterLock` (obsolete kernel-mode lock). Full catalog + extended proposals: [`Sources/Analyzers/README.md`](Sources/Analyzers/README.md).

### Performance

- **Batched prefill is now allocation-free: ~748 MB → 0 B allocated per request** (measured on Qwen3-0.6B, 272-token prompt, steady state; greedy output bit-identical before/after). The OVERFIT001 sweep of `LanguageModels/Runtime` (85 sites) pooled every per-request scratch buffer via `PooledBuffer<T>.RentArray` with **exact-length slices** wherever a callee reads `span.Length` (the discipline is load-bearing: the MoE router's `SelectTopK` iterates `logits.Length` as the expert count — the full-rented-span variant picked garbage experts and the unit suite caught it). Pooled paths: `BatchedQuantProjection.Dispatch` (the single largest allocator — 3 quant-scratch arrays per projection per layer), both `CachedMultiHeadAttention` batched variants (6+8 arrays/layer), `CachedTransformerBlock` (5/layer ×2), SwiGLU/FFN gate+up+intermediate, MoE + Qwen2-MoE routing/gather/slot buffers, `CachedGptStack` ping-pong stack buffers (`RunBatchedStack` now returns a pooled array; both internal callers return it), session prefill embedding buffer, the speculative-decoding verify path (per-step `batch×vocab` logits + probs/residual), GPT-1 adapter prefill and `SlmInferenceEngine` generate logits. Load-time/by-contract sites (engine `Load`, repackers, `KeyValueCache.Snapshot`, the convenience `Embed` overload, the documented GPT-1 skeleton) carry justified `#pragma`s. `LanguageModels/Runtime/` is now **escalated to warning** in the analyzer ratchet, so new per-request allocations on the serving runtime fail loud. Gate: `PrefillAllocationTests` (`[LongFact]`: prints B/prefill + pins the greedy output). Analyzer fix along the way: empty `[]` collection expressions lower to the cached `Array.Empty<T>()` and are no longer flagged (OVERFIT001 false positive in `KeyValueCache.Dispose`).
- **MNIST CNN training: BenchmarkDotNet-grade 503.0 ± 4.2 ms/epoch (DP×8, batch 128) — on par with PyTorch 2.11 CPU at its optimal thread count, consistently ~5–10% faster.** Both sides measured at their optima on the same box/arch/data (`MnistTrainingEpochBenchmark`, 1 op = 1 full 60k epoch, 10 iterations; `Scripts/bench_mnist_torch.py` with a thread sweep — torch's optimum is 8 threads at 524–570 ms/epoch, NOT 16, and 32 threads collapse to 13–14 s/epoch). An earlier "1.2× faster" draft claim compared against torch at 16 threads and was retracted — sweep both sides' knobs before claiming a ratio. **One-cycle LR closes epochs**: warmup→peak→cosine with peak 4–6× the base lr reaches the 5-epoch constant-lr quality in 3 epochs (−47% wall) and BEATS it in 4 (loss 0.0304 vs 0.036–0.049 band, −28% wall) — `MnistOneCycleBenchTests`. Allocation breakdown (`MnistAllocBreakdownTests`): 1.31 MB/epoch = autograd tape objects (754 KB) + trainer/Adam TPL dispatch (656 KB) → GC cost ≤1 ms/epoch (~0.2%), below the benchmark's own stddev — full zero-alloc training would buy nothing measurable and stays an explicit non-goal for performance. Details + retraction note: [`docs/mnist-cnn-training-audit.md`](docs/mnist-cnn-training-audit.md).

## [10.0.24] - 2026-06-11

_Covers everything since 10.0.21 (the 10.0.22 tag shipped without a changelog cut)._

### Added

- **Three new chat architecture families** load and generate coherently in pure C# (each validated end-to-end on a real GGUF, 0 B/token decode preserved; all new arch params default to off so existing families are bit-identical):
  - **Qwen3** (`qwen3`) — per-head QK-RMSNorm before RoPE + explicit `head_dim`. Validated on Qwen3-0.6B (~70 tok/s Q8_0).
  - **Phi-3 / Phi-3.5 / Phi-4** (`phi3`) — fused QKV (`attn_qkv`) + fused gate/up (`ffn_up` = 2×dFF) split at load, LongRoPE per-dim scaling (Phi-3.5), context capped. Validated on Phi-3.5-mini **and Phi-4 14B** (Phi-4 reuses the same `phi3` arch with no longrope + a cl100k BPE tokenizer — drops in with zero new arch code; ~3.8 tok/s Q4_K_M, 0 B/token).
  - **Gemma 2** (`gemma2`) — GeGLU FFN (gelu-tanh gate), sandwich norm (`post_attention_norm` + `post_ffw_norm`), embedding ×√d_model, dual logit soft-cap (attention `tanh(s/50)·50`, final `tanh(l/30)·30`), GQA, explicit `head_dim` 256; the `(1+w)` RMSNorm offset is already baked into the llama.cpp GGUF (loaded plain). Sliding-window deferred (context capped to 4096). Validated on Gemma-2-2B-it Q4_K_M (~18–23 tok/s, thermal-dependent).
- **Docker image for the `overfit` server.** [`Sources/Cli/Dockerfile`](Sources/Cli/Dockerfile) builds the Native-AOT `overfit serve` (OpenAI-compatible HTTP server) as a self-contained native binary on a chiselled base — a **~34 MB image, no .NET runtime, no ASP.NET**. The model is never baked in (mounted at runtime; `overfit pull` can populate a volume). [`.github/workflows/docker-publish.yml`](.github/workflows/docker-publish.yml) builds and pushes to Docker Hub on a `v*.*.*` tag or manual dispatch (`DOCKERHUB_USERNAME` / `DOCKERHUB_TOKEN` secrets); the image is tagged with the `<Version>` from `Directory.Build.props` (consistent with the NuGet/tool version) + `:latest` + `:sha-<short>`. Local helpers `Sources/Cli/docker-build.cmd` + `docker-run.cmd`; hosting/model guide in [`docs/docker.md`](docs/docker.md). Validated end-to-end (image serves `/v1/chat/completions` with a mounted GGUF).
- **`overfit` as a .NET global tool.** `Sources/Cli` now packs as a tool (`PackageId` **`DevOnBike.Overfit.Cli`**, command `overfit`): `dotnet tool install -g DevOnBike.Overfit.Cli`. This is the cross-platform-convenience channel (framework-dependent IL) alongside the Native-AOT binary + Docker image (no-runtime) — both ship from the one project (`dotnet publish -r` → native; `dotnet pack` → tool). Published by `publish-nuget.yml` next to the libraries.
- **Centralised solution versioning.** A single `<Version>` in [`Directory.Build.props`](Directory.Build.props) is now the source of truth for every package (library + `.Cli` tool) — the per-project `<Version>` overrides (which had drifted to `10.0.21`/`10.0.22`) were removed. [`bump-version.ps1`](bump-version.ps1) bumps it (`patch`/`minor`/`major`/`x.y.z`, `-DryRun`) and prints the matching `git tag` to trigger the publish workflows.
- **`Microsoft.Extensions.AI.Evaluation` runs fully locally with Overfit as the judge.** Because the Overfit M.E.AI adapter is a standard `IChatClient`, Microsoft's official LLM-as-judge evaluators (Coherence / Fluency / Groundedness / …) score responses entirely in-process — no Azure, no key, no data egress. New [`Demo/EvaluationDemo`](Demo/EvaluationDemo) (validated on a real local judge: bad answers reliably flagged 1/5 `Failed`; calibrated absolute scores want a ≥7B judge) + [`docs/meai-evaluation.md`](docs/meai-evaluation.md) with honest calibration notes. Complementary to Overfit's deterministic `RagAssert` retrieval gates.
- **MCP server — plug local Overfit AI into Claude Code / Claude Desktop / IDEs** (new package **`DevOnBike.Overfit.Mcp`** + CLI command **`overfit mcp`**). A dependency-free MCP (Model Context Protocol) stdio server — typed JSON-RPC 2.0 wire contracts (`Protocol/` DTOs) serialized via a source-generated `JsonSerializerContext` (`McpJsonContext`, the same pattern as the OpenAI server's `OpenAiJsonContext`; no SDK, no reflection, no DI) so it stays Native-AOT-clean like the rest of the serving stack — AOT-verified (zero IL/trim warnings; the ILCompiler-published native `overfit.exe` serves the full handshake). Helper scripts in `Sources/Mcp/`: `mcp-register` / `mcp-unregister` / `mcp-status` / `mcp-run` / `mcp-smoke` (.cmd). Implements `initialize` (revisions 2025-06-18 / 2025-03-26 / 2024-11-05), `ping`, `tools/list`, `tools/call`; tool-execution failures flow back as `isError` results (host model can self-correct), logs on stderr, stops on stdin EOF. Built-in zero-egress tools: **`ask`** (prompt → the loaded GGUF via stateless `Complete`), **`rag_query`** (`--rag-dir`: grounded answers with `[n]` citations over local `.txt`/`.md`, chunked + embedded with the chat model's OWN multilingual embeddings — no second model), **`transcribe`** (`--whisper-model`, lazy-loaded: WAV/MP3 → text, pure-C# Whisper). Register: `claude mcp add overfit -- overfit mcp <model.gguf>`. **Ships as a Docker image too**: a second Dockerfile target (`--target mcp`, `ENTRYPOINT ["overfit","mcp"]`) published by the Docker Hub workflow as `:mcp` / `:<version>-mcp` (layers shared with the serve image) — the host pipes stdio into `docker run -i --rm`, so no .NET install is needed (`mcp-register-docker.cmd` / `mcp-smoke-docker.cmd`; containerized handshake validated with a host-mounted GGUF). Protocol layer covered by 12 fast model-free tests; validated end-to-end against a real `overfit.exe` over stdio (Qwen3-0.6B + whisper-tiny: handshake, "Paris", cited RAG answer, verbatim JFK transcript) **and inside real Claude Code** (`claude mcp add` → `✔ Connected` → a live session drove all three tools, including a Polish `rag_query` over a Polish document — the chat-model embeddings are multilingual in practice). Docs: [`docs/mcp.md`](docs/mcp.md).
- **`min_p` sampling on `/v1/chat/completions`** (llama.cpp-server extension, supported by most local-AI clients): keep tokens with probability ≥ `min_p` × P(top) — quality-safer than `top_p` on small models. Maps to the existing `SamplingOptions.WithMinP`; takes precedence over `top_p` when both are sent.
- `OverfitClient.LoadGguf(path)` — turnkey one-line facade for in-process GGUF chat (Qwen / Llama / Mistral / Mixtral / Qwen-MoE / GPT-2 family). Auto-detects chat template, tokenizer, and stop sequences.
- `OverfitClient.LoadGguf` now loads a **bare `.gguf` with no sibling tokenizer files** — it falls back to the tokenizer embedded in the file's `tokenizer.ggml.*` metadata via the new `GgufEmbeddedTokenizer` (an `ITokenizer` adapter over `GgufTokenizer`). Sibling `tokenizer.json` / `vocab.json`+`merges.txt` are still preferred when present (unchanged). Validated by loading the Polish **Bielik-4.5B-v3.0-Instruct** Q8_0 GGUF (arch `llama`, SPM tokenizer, ChatML template — all auto-detected) and generating coherent Polish, 0 B/token.
- `OverfitClient.LoadPretrained(modelDir)` — same turnkey facade for an unpacked HuggingFace directory (`model.safetensors` [+ shards] + `config.json` + tokenizer), via `SafetensorsLlamaLoader` — no GGUF conversion step. Detects the chat template from `tokenizer_config.json`. Both factories take an optional `SamplingOptions sampling` (default greedy). The Local Agent demo now accepts a `*.gguf` file **or** a safetensors directory for `ModelPath` / `OVERFIT_MODEL_DIR`.
- `JsonGrammarConstraint(tokenizer, requireObject: true)` — optionally force the JSON root to be an **object** (until the opening `{`, only whitespace or a `{`-leading token is allowed). Prevents a model from satisfying "valid JSON" with a bare string/number/array — e.g. a quoted string that merely *contains* JSON, which some models (observed on Bielik) emit for JSON-mode. Default stays "any well-formed JSON value". The Local Agent demo's `/chat/json` and `/decision/refund` use it.
- `ChatSession.Complete(...)` / `OverfitClient.Complete(...)` — stateless one-shot generation that renders only `[system turns] + this user turn`, generates, and records nothing in the conversation history. For task-style calls (tool routing, JSON mode, RAG answers) this avoids both inheriting prior turns and accumulating across calls, so each call prefills only its own minimal prompt. `Send(...)` remains the multi-turn conversational path. In the Local Agent demo, `/agent`, `/chat/json` and `/rag/query` now use it — on Qwen2.5-3B an interleaved (no-reset) run dropped `/agent` 18.8 s → 5.6 s and `/chat/json` 18.9 s → 2.5 s (they had been re-prefilling the whole accumulated conversation, including the ~418-token RAG context, every call).
- Per-tool **argument schema enforcement** in `ToolCallConstraint`: a `ToolDefinition` may now declare ordered `ToolParameter`s (name + `ToolParameterKind` String/Number/Integer/Boolean). When present, constrained decoding forces the `arguments` object to carry exactly those keys, in order, each with a value of the declared type — the model cannot invent a key name, omit a required argument, or emit the wrong value type. Tools with no declared parameters keep the previous "any well-formed JSON" behaviour (backward compatible).
- BERT-family sentence embeddings with bit-parity vs HuggingFace / PyTorch: `SentenceEmbedder.ForMiniLm`, `ForBgeEnV15`, `ForE5` (validated cosine ≈ 1.0 on real weights).
- ReAct agentic loop driver (`ReActAgent`) over `ChatSession` + `ToolCallConstraint`, with auto-registered `finish` tool.
- Sliding-window eviction in `ChatSession` for long-running conversations (`new ChatSession(slidingWindow: true)`).
- Mixture-of-Experts inference: Qwen1.5-MoE and Mixtral-8x7B (Q4_K_M and Q8_0), validated coherent on real models.
- `DataParallelTrainer` — N replicas + gradient averaging, model-agnostic.
- Gradient checkpointing for training memory (24× reduction on 12-layer GPT-1).
- CRNN / CTC training stack: `Crnn` IModule facade, `CtcLoss` (NLL + finite-difference verified), `CtcDecoder` (greedy), `TransposeLastTwo` graph op.
- Convolution training: padding / stride / bias with correct backward (previously VALID / no-bias only); finite-difference verified.
- `Training/LearningRateSchedule` — cosine, warmup, step.
- ONNX import: linear topology (`OnnxImporter.Load`) and DAG with skip connections (`OnnxGraphImporter.Load`). External `.data` sidecar files resolved automatically. Hand-rolled protobuf parser (no `Google.Protobuf` dependency).
- LLM inference via native GGUF mmap loaders for Qwen2.5 (0.5B–32B), Llama-2/3.x, Mistral, Mixtral. K-quant kernels: Q4_K_M / Q6_K (verbatim), Q8_0 (de-interleaved).
- Three productised service packages in [`COMMERCIAL.md`](COMMERCIAL.md) — Private .NET RAG/Agent PoC, Python/ONNX-sidecar replacement, Zero-GC inference audit.
- `SECURITY.md` (disclosure policy + response timeline), `SUPPORT.md` (free vs commercial support routing), `CONTRIBUTING.md` (code style + AOT bans + CLA), `CHANGELOG.md` (this file).

### Changed

- **Parallelism consolidated into one class: `DevOnBike.Overfit.Runtime.OverfitParallel`** (the former `OverfitParallelFor` — zero-alloc function-pointer `For`, decode spin-pool `ForDecode`, `SuppressParallelismOnCurrentThread`, `DecodeMaxWorkers` — merged with the old TPL helper's `Options` / `MaxDegreeOfParallelism` / suppress-aware `For(int, int, Action<int>)`). One name, one place to look; internal-only surface (`InternalsVisibleTo`), no public-API impact.
- NuGet package licensing metadata corrected to `PackageLicenseFile` referencing `LICENSE.md` (the dual-license document), replacing a previous SPDX expression that did not describe the dual-license arrangement accurately.
- `LICENSE` renamed to `LICENSE.md` for proper Markdown rendering on nuget.org. Git history preserved via `git mv`.
- Scenario documentation under `docs/scenarios/` updated to reflect 2026-05 reality: removed stale claims about "no Transformers", "no MultiHeadAttention", "ONNX import is planned, not shipped" — these capabilities have shipped.
- `docs/scenarios/aspnet-microservice.md` code samples migrated from the old `new AutogradNode(...)` / `model.Forward(null, ...)` / `.DataView.AsReadOnlySpan().ToArray()` allocating path to the modern zero-allocation `InferenceEngine.FromSequential(...)` + `engine.Predict(...)` / `engine.Run(input, output)` path. Added a second pattern for in-process LLM / RAG / agents via `OverfitClient.LoadGguf(...)`.
- ROADMAP.md `Quantized weight storage at inference time` snapshot row updated from stale pre-mmap numbers (17.2 tok/s @ 4.40 GB heap-allocated) to current post-mmap numbers (~19 tok/s @ 3.20 GB), reconciling with README.md and docs/TECHNICAL.md.
- docs/TECHNICAL.md Qwen2.5-3B benchmark table now carries a dated "latest verified benchmark" block (date, model file, hardware, runtime, LLamaSharp version) so reviewers can tie every benchmark claim to a specific run.
- `docs/ONNX_IMPLEMENTATION_PLAN.md` archived to `docs/archive/ONNX_IMPLEMENTATION_PLAN_MVP.md` with a redirect banner pointing at README/TECHNICAL — the original MVP plan claimed `Sequential` only, no DAG, no skip connections, no BatchNorm, no Conv stride/padding, which contradicted the shipped capability set.
- README hero now leads with a single-sentence value proposition; technical descriptors moved below it.

### Performance

- **CPU decode throughput sprint (Bielik-4.5B Q4_K_M): 12.55 → ~17 tok/s (+36%), bit-identical, full suite green.** A stack of independently-measured, bit-identical levers, each A/B-validated best-of-N on a quiet box: (1) **decode worker-cap** — `OverfitParallel.DecodeMaxWorkers` (default `min(WorkerCount, 10)`, env `OVERFIT_DECODE_WORKERS`) caps the FFN matmul dispatch, since the small per-token matmuls were dispatch-overhead-bound, not bandwidth-bound, and 32 workers oversubscribed one matrix (+13%); (2) **fused SwiGLU gate+up** — `Q4KDotKernel.ProjectGateUpParallel` quantizes `hidden` to Q8_K once and runs both projections in one dispatch (+6%); (3) **decode spin-pool** — `OVERFIT_DECODE_POOL` routes decode dispatches to a cap-sized spinning worker pool (no per-op semaphore park/wake), like llama.cpp `--poll` (+6%; since made default-ON, and the busy-spin replaced with spin-then-park — see Fixed); (4) **SIMD activation-quantize** — `QuantizeActivationQ8KAvx2` (llama.cpp's is scalar — a net edge) (+4.6%); (5) **SIMD RoPE** — `RopeKernel.ApplySplitHalfAvx2` / `ApplyAdjacentAvx2` (−15% attention); (6) **SIMD cached-attention** — `CachedAttentionKernel.ComputeSingleHead` weighted-V sum (bit-identical) + reassociated score-dot (+12% long-context). Same-file gap to llama.cpp/LLamaSharp narrowed from ~1.33× to **~1.13×**. **Honest standing: still ~1.13× behind on raw decode (NOT parity); single-stream CPU decode is DRAM-bandwidth-bound** — the residual gap is memory-access efficiency, not ALU, so closing it further needs structural (not kernel-ALU) work. Overfit keeps its −36 % working-set + ~1 B/token edge throughout.
- **`DecodeProfiler`** — public, off-by-default, zero-overhead-when-off per-component decode profiler (Attention / FFN / LM-head / Sampler / whole-token). AOT-safe (no LINQ/reflection). Drove the sprint: confirmed FFN ≈ 78 % of decode, killed measured-worthless optimizations (streaming-attention, argmax-fusion, sampler-opt).
- **Repacked 8×8 K-quant GEMV kernels (AVX2, opt-in `OVERFIT_REPACK_GEMV=1`).** `Q4KGemvKernel` / `Q4KRepack` — faithful port of llama.cpp `ggml_gemv_q4_K_8x8_q8_K` (`block_q4_Kx8`, 8 weight rows interleaved → 8 outputs in SIMD lanes, no per-row horizontal reduction); validated `maxRelDiff ≈ 1.4e-6` vs the 1-row kernel; wired into the decode FFN gate/up projections (+6.8 %). `Q6KGemvKernel` / `Q6KRepack` — a **novel** AVX2 Q6_K 8×8 GEMV (llama.cpp ships no x86 Q6_K 8×8, only ARM NEON + a scalar generic), built on `maddubs` with the `−32` bias folded via the `m32s` trick; validated ~1.7× the 1-row kernel single-thread and bit-close to a scalar oracle across sizes/seeds. Library assets — the Q6_K kernel is intentionally **not** wired into decode (the down-projection is DRAM-bandwidth-bound, so it measured no end-to-end gain and the repacked copy costs RAM).
- **MNIST / CNN training: full 60k × 5-epoch train ~6.1 s → ~2.1 s (2.7×) at identical final loss.** Three measured levers: (1) the existing `DataParallelTrainer` applied ×8 with the **linear LR rule** (lr×R beat √R on final loss) + batch 128/replica; (2) **AVX2 MaxPool2D pool=2 kernel** — the scalar branchy horizontal-max/argmax tail replaced with shuffle/permute deinterleave + GE-mask blends + exact INT32 index math, bit-identical **values and argmax indices** (indices drive the backward scatter), op −26% (gated by fast `MaxPoolPool2Avx2ParityTests`); (3) suppress-guard fixes (see Fixed). Full per-op audit — including measured dead-ends (int8 training forward 0.61×, VNNI ≈0, ReLU-bwd Vector512 ≈0) and why 16 physical cores are already saturated — in [`docs/mnist-cnn-training-audit.md`](docs/mnist-cnn-training-audit.md).
- **Q8 KV-cache attention kernel (Phase 1).** `CachedAttentionKernel.ComputeSingleHeadQ8` + `Q8KvQuant` — attention over per-position symmetric-int8 K/V (one F32 scale per cached vector, query stays F32), the foundation for a ~4×-smaller KV cache (longer context in the same RAM). Validated cosine ≈ 0.99999 vs the F32 attend across seq 8–1500 / headDim 64–128. Library asset; the int8 cache storage + write path is a follow-on.

### Removed

- `OverfitPool<T>` — empirically slower than `ArrayPool<T>.Shared`-wrapped `PooledBuffer<T>` (3× single-thread, ~3000× multi-thread contention under benchmark). Benchmarks retained in `Sources/Benchmark/` as a regression dossier.

### Added

- `BatchedPrefillParityTests.BatchedPrefill_MatchesSingleToken_RealChatMLTokens` — a default-run `[Fact]` that prefills a real ChatML prompt (special tokens + long system message, ~50 tokens) through the batched path and asserts the engine greedily generates coherent text ("Paris"). Closes the test gap where batched prefill was only ever exercised with a 3-token prompt and a skipped `[LongFact]` parity check.

### Fixed

- **Decode spin-pool burned 100% CPU at idle** (field report: a serving container on a 16-core laptop pegged all cores while waiting for requests — the default-ON pool's workers pure-hot-spun between tokens). The pool is now **spin-then-park**: workers hot-spin ~1–2 ms past the last dispatch (so a token in flight never parks — decode throughput unchanged, 0 B/token preserved), then park on a semaphore; the wake protocol is missed-wake-free (worker registers before its final generation re-check, dispatcher bumps the generation before reading the parked count). Idle process: ~10 effective cores → **~0**. The `OVERFIT_DECODE_POOL=0` workaround is no longer needed (it costs ~28% decode on small models). Gated by `DecodePoolIdleBurnTests` (`[LongFact]`: < 1 effective core during a 3 s post-decode idle window).
- **Five training graph-ops ignored `SuppressParallelismOnCurrentThread`** (SDPA backward, BatchNorm2D backward ×2, LSTM forward + backward used raw `Parallel.For`), so inside `DataParallelTrainer` replicas they oversubscribed the box (R replicas × N threads). All five now dispatch via `OverfitParallel.For`, which inlines under suppression — the audit measured suppression as load-bearing (disabling it: 1.8× slower).
- **`BertEncoder` arena `OutOfMemoryException` at full sequence length.** The arena was sized from an activation-data estimate, but the encoder's `ComputationGraph` holds the whole forward tape live (every layer's activations + a per-node gradient buffer) until `Reset()` — so the real peak at `T = MaxSequenceLength` (256) is ~2.5× the data estimate. The previous +25% margin was only ever enough because short sentences (and the MiniLM/BGE/E5 parity checks) never reached full length; a full-length 256-token passage — exposed by Polish RAG chunks, which sub-word heavily — threw `NativeBuffer exhausted`. Arena now sized at 2.5× the estimate. Guarded by `MiniLmFullLengthTests` (`[LongFact]`).
- **Native-AOT guard (CI) failed to publish.** Two real issues plus a tooling mismatch: (1) `BytePairEncoder.ParseVocabJson` used reflection-based `JsonSerializer.Deserialize<Dictionary<string,int>>` — `RequiresUnreferencedCode` + `RequiresDynamicCode` (IL2026 / IL3050), which genuinely breaks under Native AOT; rewritten to a reflection-free `JsonDocument` parse. (2) `ArrayPoolEventSource` triggered IL2026 on `EventSource.WriteEventCore`; suppressed with justification (the calls pass only primitive `EventData*` payloads, so they are trim/AOT-safe). Also enabled the nullable **annotation** context on `Main` (`<Nullable>annotations</Nullable>`) so its pervasive `?` reference annotations stop emitting CS8632 (which the guard's `TreatWarningsAsErrors` turned into errors), removed an unreachable-code path (CS0162) in `FastTensor`, and scoped the CI guard so it promotes only trim/AOT (IL) warnings to errors — the `IDisposableAnalyzers` (IDISP*) and XML-doc (CS15xx) warning families, which are intentional and unrelated to AOT, no longer fail the job.
- **Constrained decoding (tool calls / JSON mode) ran to `MaxNewTokens` instead of stopping when the structure completed.** Once a `ToolCallConstraint` / `JsonGrammarConstraint` closed its root value, the only still-unmasked tokens were trailing whitespace, and greedy kept sampling them up to `MaxNewTokens` — wasting ~`MaxNewTokens` decode steps per call and appending a whitespace tail to the output. `ChatSession.Generate` now breaks as soon as `constraint.IsComplete` is true. Measured on Qwen2.5-3B: a guaranteed-JSON reply went 16.8 s → 2.4 s, the three demo agent/JSON calls went from 768 generated tokens to 74, and the whitespace tail is gone.
- **Tool-call `arguments` keys were unconstrained, so a model could pick the right tool but emit wrong/missing argument names.** Observed live: the model routed to `create_ticket` correctly but produced `{"email", "priority", "description"}` instead of the handler's `{"customerEmail", "subject", "priority"}`, so dispatch failed. Now that a tool can declare a parameter schema (see Added), the demo's tools do, and the constraint forces the exact keys/order/types — the same request now yields a valid, dispatchable call. Guarded by fast model-free `ToolCallConstraintTests` (exact keys, wrong-key rejection, wrong-type rejection, order enforcement, missing-key rejection).

- **Qwen2/Qwen2-MoE GGUF: wrong RoPE rotation convention corrupted multi-token attention.** The GGUF loader applied **adjacent-pair** RoPE `(x[2i], x[2i+1])` to Qwen2 Q/K weights, but llama.cpp stores them in the HF/NEOX **split-half** layout `(x[i], x[i+d/2])` (unlike Llama/Mistral, which llama.cpp permutes to adjacent at conversion). The mismatch is invisible at position 0 (identity rotation) but corrupts every later position — attention collapsed onto the current token, so any real chat with a system message (≥ a handful of tokens) produced degenerate, space-less output (`"France'scapitalistouredisParis."`) while short prompts looked fine. The HF-safetensors loader already permuted Q/K for adjacent rope (validated), so only the GGUF path was affected, and it was masked because the integration tests used a 3-token prompt + a `[LongFact]` parity check. Added `GPT1Config.RopeSplitHalf` (set for `qwen2`/`qwen2moe` GGUF), threaded through `RopeTable` → `RopeKernel`. Verified against HF/transformers loading the identical GGUF: Overfit now matches (`"The capital of France is Paris."`), and the full in-process RAG + tool-calling + JSON agent stack works correctly on Qwen2.5-3B. Guards (all fast / CI-runnable): `RopeConventionTests` — model-free kernel checks (relative-position invariance, adjacent≠split-half, position-0 identity) plus tiny (~40 KB) `tiny-qwen2.gguf` / `tiny-llama.gguf` fixtures (`Tests/test_fixtures/gguf/`, regenerate via `Scripts/make_tiny_gguf_fixtures.py`) that load through the real loader and assert the arch→`RopeSplitHalf` wiring; plus `BatchedPrefillParityTests.Engine_GeneratesCoherentText_ForLongSystemPrompt` (`[LongFact]`, real-model integration guard).
- **`BertEncoder` arena under-sizing → `OutOfMemoryException` on longer inputs.** The autograd arena was sized as `NumLayers · T · dFF · k`, which ignored the attention-scores term (`heads · T²`) that dominates at the sequence-length limit — so embedding a paragraph-length text (near the 256-token default) threw `NativeBuffer exhausted`, violating the encoder's contract that inputs up to `MaxSequenceLength` are valid. Re-derived the arena from an explicit per-layer tape estimate (`2·heads·T² + 2·T·dFF + 16·T·d`, +25% headroom). Surfaced while wiring in-process RAG over real documents.
- **Native AOT guard now actually verifies Native AOT.** Previously the `aot-guard` CI job ran `dotnet publish` on `Sources/Main` (a class library), which does not invoke ILCompiler — only an executable can be AOT-compiled. The check was symbolic and would not catch trim/AOT-incompatible code added to the library. Replaced with a thin `Sources/AotSmokeTest` console exe that references `DevOnBike.Overfit`; the CI job now publishes the smoketest under `-p:PublishAot=true -p:TreatWarningsAsErrors=true` on Ubuntu (with `clang` + `zlib1g-dev` installed) and executes the produced native binary as a runtime smoke check.
- `devskim` and `checkmarx-one` GitHub Actions workflows now target the `main` branch — previously they targeted the non-existent `master`, so scans never triggered automatically.
- GPT-2 loader peak-RAM regression: lazy chunk streaming reduces peak load RAM from ~2× steady-state to ~1× steady-state.
- RoPE row-permutation bug in `SafetensorsLlamaLoader` (HF rotate-half vs GGUF adjacent-pair on q/k) — validated coherent on real Qwen2.5-0.5B.
- Mixture-of-Experts `norm_topk_prob` handling is now architecture-aware (`qwen2moe` = raw softmax, Mixtral = renormalised) — verified coherent on full 24-layer Q8_0 run.

### Security

- Two GitHub security-scan workflows (DevSkim, Checkmarx) reactivated by fixing the dead `master`-branch trigger. Future runs will surface SARIF findings to the GitHub Security tab.

## [10.0.21] - 2026-06-05

### Added

- **`overfit` global CLI** — a single self-contained Native-AOT binary (`pull` / `list` / `chat` / `serve`). `pull` resolves a model alias, a HuggingFace `owner/repo`, **or a direct `https` URL**; downloads stream to a local store (`~/.overfit/models`) with **SHA-256 verification** (HuggingFace LFS `oid`, or a sibling `{url}.sha256`) and **HTTP-Range resume** of interrupted transfers. Set `HF_ENDPOINT` to route through a HuggingFace mirror (e.g. `https://hf-mirror.com`) when `huggingface.co` is blocked.
- **`DevOnBike.Overfit.Server`** (new NuGet package) — a dependency-free, OpenAI-compatible HTTP server (`OverfitOpenAiServer`) built on `System.Net.HttpListener` + `System.Text.Json` source-gen, no ASP.NET Core, Native-AOT friendly. Exposes `/v1/chat/completions` (streaming SSE + non-streaming, with `response_format` JSON / JSON-Schema constrained output), `/v1/models` and `/health`. Backs `overfit serve`; the ASP.NET demo shares the same DTOs + request→runtime mapping so the wire contract can't drift.
- **`DevOnBike.Overfit.Exceptions`** — a domain-exception hierarchy: `OverfitException` (base) with `OverfitFormatException` (malformed/inconsistent model or data file) and `OverfitRuntimeException` (invalid state / unsupported operation). Catch `OverfitException` to handle any Overfit-domain failure distinctly from system and programming errors.

### Changed

- Domain throw sites across the runtime moved onto the `OverfitException` hierarchy (`InvalidDataException` → `OverfitFormatException`; `InvalidOperationException` / `NotSupportedException` → `OverfitRuntimeException`). The `ArgumentException` family and `ObjectDisposedException` are intentionally unchanged (they signal programmer/argument errors, not domain failures).
- `DevOnBike.Overfit` no longer emits a legacy `*.symbols.nupkg` — debug symbols are embedded in the assembly (`DebugType=embedded`).
- **Source Link** (GitHub) enabled for all published packages, so consumers can step into the exact source from the embedded PDBs.

## [10.0.15] and earlier

Pre-`10.0.15` history is not retroactively documented in this changelog. See `git log 10.0.15 --oneline` for the historical commit record. From this entry forward (10.0.16+), changes are tracked here per Keep-a-Changelog conventions.
