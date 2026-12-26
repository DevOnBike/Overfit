# Bug hunt: Sources/Main/Runtime

- Timestamp (UTC): 2026-12-22 18:29. Commit: a3694c0.
- Score: 8 points, 4 defects. Ended by scope (no build, no test, no execution). README read.

## 1. The decode pool is invisible to DispatchCount and to the occupancy report
- Breaks: with the decode pool on (default, not Android), `ForDecode` records no dispatch and no occupancy.
  `OccupancyReport` can print "every call took the inline fast path" while all dispatches ran on the decode pool.
- Where: `Sources/Main/Runtime/OverfitParallel.cs`, `ForDecode` (about line 1229) against `For`
  (`CountDispatches`, `MeasureOccupancy`); docs of `CountDispatches` say "count every real fan-out".
- Notice today: they would not. The numbers look plausible and are low.
- Test: with the pool on, run one `ForDecode` of 2+ items and assert `DispatchCount == 1`.

## 2. Chunks with start > end and start > rangeEnd
- Breaks: chunk start is not clamped, chunk end is. n=40 on 32 workers: chunk 31 is [62, 40).
  `SingleTokenProjectionKernel.ProjectChunk` then builds `new Span<float>(ptr + 62, -22)` and throws.
  Reachable through public `ProjectParallel` when inputSize*outputSize >= 1,000,000 and outputSize is small.
- Also: `RecordOccupancy` adds negative widths. n=100 on 32 chunks gives items=16, not 100, so the
  "uniform-cost reference" reads 8.00x. The source comment at that loop says 1.28x.
- Where: `OverfitParallel.For` and `ForDecode` descriptor fill; `RecordOccupancy`;
  `LanguageModels/Runtime/SingleTokenProjectionKernel.cs:255`.
- Notice today: an ArgumentOutOfRangeException for the kernel; nothing for the report.
- Test: for n in 2..200, assert every body call has `rangeStart <= start <= end <= rangeEnd`.

## 3. A nested For from the caller's own chunk does not deadlock; it corrupts the dispatch
- Breaks: `System.Threading.Lock` is reentrant. The caller runs the last chunk inside `_gate`.
  A nested `For` there resets `_completion`, `_nextChunk` and `_chunks` while outer workers are in flight.
  `ForDecode` has the same shape with `_decodeGate`: unclaimed outer chunks lose their generation and never run.
  Nested from a worker chunk does deadlock. The class doc states only "deadlocks".
- Interleaving: outer publishes and releases N-1; caller body calls For; inner overwrites `_chunks`;
  an outer worker wakes, claims index 0 of the inner dispatch.
- Where: `OverfitParallel.cs` class doc "Non-reentrant", `For`, `ForDecode`.
- Notice today: they would not (partial output), or a later hang. No live nested call site was searched exhaustively.
- Test: nested `For` from a body must throw (`_gate.IsHeldByCurrentThread`) or run inline.

## 4. The public `DecodeMaxWorkers` setter has no effect on the default decode path
- Breaks: the pool size is the readonly `_decodePoolSize`. A write changes only the pool-off path.
- Where: `OverfitParallel.DecodeMaxWorkers`. No writer found in Sources or Tests.
- Notice today: they would not. Only the doc of the internal `DecodePoolSize` says so.
- Test: set it to 1, run `ForDecode`, assert one body call.

## Shared root causes
Finding 2 has two symptoms (kernel throw, occupancy reference). Findings 1 and 4: the decode pool is a second
dispatcher that the main pool's public knobs and counters do not reach.

## Coverage
Reviewed and found clean: decode claim word (`DecodeChunkClaim`), decode park/wake, main-pool
semaphore/countdown accounting, region-major coverage of the range, `GcHandleScope`.

Not reached or only partly read: `OverfitEnvironment` (names only), `IClock`, `SystemClock`, bodies of the
Q4K/Q6K/Q8 kernels and attention heads against inverted ranges, nested-call search.

Low, not counted: `MeasureOccupancy` toggled during a dispatch gives a wall time from a zero timestamp
and stale `BusyTicks`.

## Score
Below 21 with the scope ended: the core claim and wake protocols showed no defect on reading.
