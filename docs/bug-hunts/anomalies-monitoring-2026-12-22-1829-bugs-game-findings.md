# Bug hunt: Sources/Anomalies/Monitoring

- UTC: 2026-12-22-1829. Commit: a3694c0.
- Score: 16 of 21 points (8 defects).
- Run ended: BY SCOPE (the parts listed under "Not reached" were not read; the hunt did not hit the time cap).
- README: `Monitoring/README.md` exists and was read.
- Read only. Nothing was built, run, or measured. All findings come from source reading.
- Scope was extended into `Incidents/AnomalyGuard.cs`, `IncidentTracker.cs` and `Hosting/AnomalyGuardService.cs` to follow the outcome states.

## 1. A total blackout skips the silent-pod check
- What breaks: when no pod returns any series, `ReadAsync` returns null and `RunCycleAsync` returns `Blind` before `RunCycle`. `RunSilentPods` never runs, so "every pod is silent" raises no incident, while "one pod of twelve is silent" does.
- Where: `Hosting/AnomalyGuardService.cs` `RunCycleAsync` (`if (window == null)`); `Monitoring/PrometheusMetricWindowSource.cs` `ReadAsync` (`pods.Count == 0`).
- Notice today: one warning log. No counter for blind cycles. `overfit_guard_pods` and `overfit_guard_blind_metrics` keep the last healthy values. The staleness alert in `k8s/lab/guard-alerts.yaml` fires after 900 s, and says nothing about pods.
- Test: a source that returns null, a roster with 12 pods, `SilentPodCycles` cycles; expect a silent-pod incident or a blind-cycle series.

## 2. The roster contains only ReplicaSet-owned pods
- What breaks: `PodOwnershipQuery` pins `owner_kind="ReplicaSet"`. StatefulSet, DaemonSet, Job and bare pods are never in `KnownPods`. A dead StatefulSet replica raises nothing. Those pods also get no node, creation time (no warm-up grace) or peer group. For a StatefulSet-only scope `RefreshAsync` returns -1 on every cycle and `RunSilentPods` returns at `known.Count == 0`.
- Where: `Monitoring/PromqlCatalog.cs` `PodOwnershipQuery`; `Monitoring/PrometheusTopologySource.cs` `RefreshAsync`, whose comment and class doc say a StatefulSet owner "is kept as it stands".
- Same method builds the selector with `DataCenter.West` only, so with a data-centre label set, East pods are also absent from the roster.
- Notice today: "topology stale" warning for a pure StatefulSet scope. Nothing at all for a mixed scope.
- Test: a stub that applies the `owner_kind` matcher. `AnOwnerThatIsNotAReplicaSetIsTheWorkloadItself` passes because its stub ignores it; `PromqlTopologyQueryTests` pins the filter.

## 3. An open incident resolves when its channel goes blind
- What breaks: `CloseAbsent` ages every unmatched incident and emits `Resolved`. It receives no information about `InsufficientData` or a missing channel. A failed custom query, a metric that stops being exported, or a pod that drops out as stale therefore reports the problem as ended.
- Where: `Incidents/IncidentTracker.cs` `CloseAbsent`; `Incidents/AnomalyGuard.cs` `RunCycleCore` (`reporting == 0` then `continue`).
- Notice today: the operator reads `resolved`. The blind count is on another line.
- Test: open an incident on a channel, feed NaN for that channel for `ResolveAfterMissingCycles` cycles; expect no `Resolved`.

## 4. "50ms" sets a latency floor of 0.05 ms
- What breaks: `MetricQuantity` scales time to seconds (`ms` = 0.001). `LatencyP50Ms/P95Ms/P99Ms` hold milliseconds (`MetricMap.Histogram` multiplies by 1000). A floor written as "50ms" is 1000 times too small, so the gate is effectively off.
- Where: `Monitoring/MetricQuantity.cs` `Units`; consumed by `AnomalyGuardConfigReader.ReadThresholds`. `AnomalyGuardConfigFile.Thresholds` doc recommends "50ms".
- Notice today: no problem line; only more latency findings. The lab config uses bare numbers, so it is not affected.
- Test: read a threshold "50ms" for `LatencyP95Ms`; expect 50. The existing test pins `"50ms" -> 0.05`, which is right only for a custom channel in seconds.

## 5. A custom query timeout fails the whole cycle
- What breaks: `FillCustomAsync` handles only a non-success status. A timeout, a connection error or an invalid body throws, and the cycle is discarded. The comment says that is what it avoids.
- Where: `Monitoring/PrometheusMetricWindowSource.cs` `FillCustomAsync`. A non-success status is also dropped with no status in any log.
- Notice today: `overfit_guard_cycle_failures_total`.
- Test: an HTTP handler that throws only for the custom query.

## 6. Several series for one pod overwrite each other without a count
- What breaks: built-in and custom fills write every series of a pod into one destination; the last one wins. `Ratio` kind and verbatim `query` entries have no `sum by (pod)`, so a two-container pod, or two data centres with equal pod names, give an arbitrary value.
- Where: `PrometheusMetricWindowSource.ReadAsync` and `FillCustomAsync`; `MetricMap.Build` (`Ratio`).
- Notice today: they would not.
- Test: two series with the same `pod` label; expect a rejection or a count.

## 7. One decided cohort hides the undecided cohorts
- What breaks: `decided |= result.Status != InsufficientData`, so a cohort that was never compared is not counted in `UnevaluableMetrics` if any other cohort decided. Trend and rule `InsufficientData`/`WarmingUp` are counted nowhere (trace only).
- Where: `Incidents/AnomalyGuard.cs` `RunPeer`, `RunTrend`, `RunRules`.
- Notice today: they would not, unless a trace flag is on.
- Test: two peer groups, one with 2 pods; expect a non-zero unevaluable count.

## 8. The CSV loader turns a missing value into zero
- What breaks: `ParseFloat` returns 0 for an empty or unreadable cell. The repository rule is missing = NaN. `OfflineTrainingJob` trains on these zeros.
- Where: `Monitoring/HistoricalCsvLoader.cs` `ParseFloat`.
- Notice today: `skippedRows` counts only bad timestamps.
- Test: a row with an empty cell; expect NaN.

## Shared root causes
- 1 and 3: absence of data is handled per channel inside the cycle, but no later stage receives it.
- 2: the topology query is narrower than the metric query.

## Reviewed, no defect filed
`LearnedState`, `LearnedStateText`, `SuppressionStore`, `OperatorLabelStore` (read/write), `ConfiguredFloorSource`, `ObservedRange`, `StaticMaintenanceCalendar`, `GuardScopeResolver`, `GuardTelemetry`, `PrometheusHistoricalSource`, `MetricHistory`, `FloorCalibrator` (code without doc comments), `AnomalyGuard.Adjust`.

## Not reached
`PromqlCatalog` default templates (the body of `OverfitServerQueries`), `MetricNameCatalog`, `MetricDiscovery` first 100 code lines, `PeerSignalCatalog`, `PeerNoveltyTracker` first 100 lines and its `GapSeries`, `LearnedStateSnapshot`, `Abstractions/`, `AnomalyGuardConfigReader` first 90 lines, `IncidentPipeline`, `IncidentGrouper`, the detectors in `Sources/Main`, `Rules/`.
`PrometheusMetricSource` was read; no production caller was checked.
