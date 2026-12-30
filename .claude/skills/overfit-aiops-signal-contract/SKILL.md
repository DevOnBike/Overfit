---
name: overfit-aiops-signal-contract
description: Write the contract for a metric or channel BEFORE it is implemented — instrument type, unit, PromQL, scope, cardinality, cadence, minimum samples, missing-data and reset semantics, the healthy and anomalous expectation, whether the mechanism can reach a verdict at all, and the refuting arm. Use before an analyst or architect marks a new detector, channel or binding READY, and before adding any entry to a guard config. Every field here exists because a channel shipped without it and looked like it was working.
model: opus
color: cyan
---

# The signal contract — settle what it IS before anyone binds it

A channel that is bound wrong does not fail. It reports a number, the guard evaluates it, the dashboard
draws it, and **it carries no information** — which is indistinguishable from a healthy cluster. Four
channels in this repository shipped that way, each broken differently, and every one of them was found by
accident days later.

**This is step 2 and step 6 of [`docs/aiops/aiops-task-protocol.md`](../../../docs/aiops/aiops-task-protocol.md)
done properly**: name the artefacts before measuring, and prove the workload actually emits the metric.
Fill the contract, paste it into the plan or the task row, and only then let anyone write a binding.

## The four that got through, because they are the argument for the fields below

| channel | what it reported | what was actually wrong |
|---|---|---|
| `OomEventsRate` | `0.0`, always | `container_oom_events_total` reads **0 for a pod Kubernetes reported `OOMKilled`**. Across 43 series cluster-wide over an hour, the only value present was 0.0. **A permanently-zero channel is the perfect disguise**: it is exactly what a healthy channel looks like |
| `CpuThrottleRatio` | a perfect climb, every window | Bound as `kind: Ratio`, which `MetricMap.Build` renders as `{name}{selector}` — **no `rate()`, no division** — so the channel queried a raw cumulative counter. It became **the largest single source of findings, 12 of 22 rows, in a window where the true ratio was 0.0000 on all twelve pods** |
| `ErrorRate` | errors per second | The contract documents `[0,1]`, a fraction. The same config file's own comment said the channel was *"left out and reported blind"* while the block below it bound the counter anyway — **the two halves of one file described different configurations, from the day it was written** |
| `ScrapeCoverage` | nothing, then nothing differently | Needed `Query` and `Calibrated` fields that did not exist on the binding type. And the first fix's join returned **no series** for pods whose right-hand side was absent — which on a healthy cluster is every pod — turning *always zero* into **always blind** |

## The contract

Copy this block, fill every line, and **write `UNKNOWN` where you do not know** rather than leaving it out.
A blank line is the failure this skill exists to prevent.

```
SIGNAL CONTRACT — <channel name>
  instrument        counter | gauge | histogram | summary
  unit              the mechanism's unit, spelled out (cores, seconds, bytes, ratio 0..1, events/s)
  query             the exact PromQL, with %selector%
  scope             namespace, pod regex, workload — and what it must NOT match
  labels            expected labels; cardinality budget
  aggregation       how it is combined across pods, and why that is the right one
  cadence           scrape interval; window step; retained window
  minimum samples   what the detector needs, and whether the cadence can supply it
  missing data      what an absent series means, and how it is distinguished from zero
  reset             what a counter reset / pod restart / rollout does to it
  healthy           the value and spread when nothing is wrong — measured, not guessed
  anomalous         the value under the fault it is meant to catch — measured
  separation        healthy-to-faulted, as a ratio or an absolute gap in the unit above
  verdict reachable can this mechanism ever say Anomalous? what gates must the input clear?
  refuting arm      what observation would show this channel carries no information
```

## The four questions that kill a channel before it is written

Answer these first. A `no` here makes every field above irrelevant, and finding that out costs an hour
instead of a fortnight.

**1. Can the mechanism reach a verdict at all?** Not "is the series present" — can the detector's gates be
cleared by real data? Two ways this has failed here: a scalar-per-pod channel could never clear
`MinimumSamplesPerPeer` (30), so its verdict was `InsufficientData` every cycle by arithmetic; and the
absolute rule needs 20 samples, derived as `ceil(RecentWindow / window.Step)` — **raise the step and the
channel is permanently `WarmingUp`, which reads exactly like a quiet cluster.**

**2. Can it report while the thing it detects is happening?** `RS-6` was **refuted as specified** for this
reason and it is the sharpest example in the repository: Kestrel's `queued_connections` only moves when the
server is at a concurrency limit — and at that limit the `/metrics` scrape cannot be answered either.
Measured with the limit as the only variable: no limit, 40 holders → 6/6 scrapes succeed and the counter is
always 0; with the limit, same load → **0/6 scrapes, nothing observable at all.** A channel that goes dark
exactly when it has something to report is worse than no channel.

**3. Does absence read as health?** Trace what the guard does when the series is missing, when the join
drops a pod, when the pod is new, and when the exporter is down. **Absence of series is NEVER `Healthy`** —
it is `InsufficientData` or `QueryFailed` or a counted `blind`, and if the code cannot express that, fix
that before adding the channel.

**4. Does the environment actually produce it?** `CpuThrottleRatio` had **0 series** in the lab namespace
for weeks because `container_cpu_cfs_throttled_periods_total` only exists on containers **with a CPU
limit**, and no `lab-workload` pod had one. The metric was correct, the binding was correct, the cluster
could not supply it. Check on the target environment, not on your reading of the exporter's docs.

## Where the channel should live — decide it here, not later

**Custom binding or a `MetricIndex` member?** Default to a **custom binding**, and the reason is measured
rather than stylistic: an enum member with no binding on a given cluster reports `blind` **every cycle,
for ever** — `ErrorRate` does exactly that today — and degrades `GuardCycleResult.IsPartiallyBlind` as a
side effect of merely existing. A custom binding is *absent* when unconfigured; an enum member is
*missing*. Promote only when the channel is universal.

**The reason usually given for not promoting is wrong and should not be repeated**: `MetricIndex` has 13
members while `MetricSnapshot.FeatureCount` is 12, and that constant is the autoencoder's input contract —
the two are already decoupled, so a fourteenth member would not touch the learned models.

**One asymmetry to know about before you rely on a floor**: custom bindings carry `MinGap`,
`MinTrendChange` and `MinGapChange` but **no configured step floor**, so `ConfiguredFloorSource` falls back
to the calibrator for them.

## Two more traps worth one line each

**Do not bind two names for one event.** `container_pressure_cpu_waiting` and `..._stalled` were measured
side by side under starvation at **0.48682 vs 0.48681** — for a single-container cgroup they are the same
event, and binding both would have duplicated one signal into two "independent" findings.

**A configured binding overrides a correct built-in template.** Both `OomEventsRate` and `CpuThrottleRatio`
were broken this way — the catalogue's template was right and the deployment's entry was wrong, in opposite
directions. Fixing the template is not enough; read the deployed config back.

## What "done" looks like

The contract is filled, every `UNKNOWN` is either resolved or named as an open question in the plan, the
four questions are answered, and **the healthy and anomalous numbers came from a measurement rather than
from an expectation**. If `separation` cannot be stated in the unit at the top of the contract, the channel
is not ready — a threshold reasoned about in one unit and evaluated in another is the trap `CLAUDE.md`
names, and it has arrived through configuration here at least twice.
