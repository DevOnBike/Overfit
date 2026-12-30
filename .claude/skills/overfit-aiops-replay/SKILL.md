---
name: overfit-aiops-replay
description: Replay a recorded window through the anomaly guard and score the whole detector — detected or not, how late, how many false positives before it, whether it returned to healthy, whether the scope it named was right. Use after any change to what the guard detects, to compare two configurations on identical data, and to turn "it fired" into a number. Read-only on the cluster; it replays recordings, it does not inject faults.
model: opus
color: cyan
---

# Replay a window, and score the detector rather than the cycle

A fixture proves a code path. An injected fault proves the chain. **A replay proves what an operator would
have seen** — including the part nobody measures: how long they would have stared at a healthy screen while
the incident was already happening.

This is the procedure that turns *"the channel fired"* into *"it fired in the third cycle, after two false
openings, and named the wrong pod"*. It is also the only way to compare two configurations honestly,
because it is the only one where **both arms see byte-identical data**.

## Why this exists as a procedure and not as a habit

Every number below has been got wrong here at least once by replaying casually.

- **The replay is faithful — that was measured, not assumed.** Replaying `AN-A1`'s own 24-hour window cold
  reproduced **all 11 incidents in the same 11 cycles**, and 288 cycles run in **4.8-5.9 s**. That is the
  fact the whole procedure rests on: if the replay were not deterministic, none of the comparisons below
  would mean anything.
- **The same window can give 11 or 33 incidents depending on one setting.** `AN-F1`: with learned seasonal
  history the guard opened **33** incidents against **11** on an identical 298-cycle window — a 3x noise
  difference invisible to any single run. **Replay is how a configuration change gets a number instead of
  an opinion.**
- **The guard's own log will not tell you what fired.** It prints finding lines only when an incident
  **changes state**, so the cycles that matter report `findings=3` and say nothing about what those three
  were (`XC-16`). A replay that reads the log rather than the returned decisions measures the logger.
- **Detection delay is a real quantity and it is large.** `AN-C1`: an injected 100 KB/s leak was caught by
  `GcGen2HeapBytes` in the **first cycle** and by `MemoryWorkingSetBytes` only **30 minutes later**. A
  replay that reports "detected" without the delay hides the entire difference between those two channels.

## Before you replay: the recording must be admissible

**A replay of a contaminated recording is fast, repeatable and wrong.** Run the gate:

- `LabWindowValidator` rejects a recording that is not usable, and `LabWindowFixtureTests` runs it on every
  `dotnet test` with one reproduction of each real failure, so the validator cannot go vacuous.
- **Verdicts are per channel** (`AN-F5`): a recording can be valid for CPU and rejected for latency. Do not
  take a single pass/fail for the file.
- **The window must be flat in the quantity being judged, not merely free of injected faults.** `AN-D3`'s
  09:47 window read `Healthy` for a reason that had nothing to do with the detector: its first half held a
  post-reboot spike, so the halves showed a *fall* during a rise. See `overfit-anomalies-lab-window`.

## What a replay must report

Not "it fired". These, every time, because each one has been the answer that mattered at least once:

| line | why it is on this list |
|---|---|
| **detected: yes / no** | the headline, and the least informative line here |
| **detection delay** — cycles and wall time from fault onset to the first opened incident | `AN-C1`: two channels on the same fault, 1 cycle against 30 minutes |
| **first useful verdict** — the first cycle whose output would have told an operator *where* to look | "detected" and "actionable" are different moments |
| **false positives before onset** | a detector that fires late but was noisy for an hour beforehand has not detected anything; it has been shouting |
| **status after the fault clears** — and whether it returned to `Healthy` | a detector that never recovers is a permanently red screen (`AN-D1`) |
| **`WarmingUp` / `InsufficientData` counts** | **the silence audit.** `PS-3`: a rule needs 20 samples and a window step over 45 s makes it permanently `WarmingUp` — which reads exactly like a quiet cluster |
| **scope: was the named subject right** | `AN-D3`: a fleet-wide step must report against the WORKLOAD with `NamesAPod` false; naming one pod is a different, wrong answer |
| **rollout correlation** | `AN-A5`: a plain `rollout restart` lifts findings 0 → 6, and the guard counts `pods=24` mid-rollout |
| **old vs new ReplicaSet distinguished** | twelve replaced pods under an unchanged topology gave a median of **1** finding against **14** for a StatefulSet — the control that made the first number mean anything |

## How to run one

1. **State the premise first** — which window, which configuration, what you expect to see, and **what
   observation would refute it**. Write it before the numbers exist.
2. **Replay through the driver, not through a rebuilt loop.** `MS-3` shipped the historical replay driver
   and the discriminated `GuardCycleOutcome`; a hand-rolled loop measures your loop. Note `MS-3`'s own open
   item: the `[LabFact]` replay has never run under the now-required `OVERFIT_REPLAY_START_UTC`.
3. **Read the returned decisions, never the log** (see `XC-16` above).
4. **For a comparison, change ONE thing** and replay the same recording twice. `AN-F1`'s 11-against-33 is
   what this buys.
5. **Distinguish the five states** — `Detected` / `Healthy` / `WarmingUp` / `InsufficientData` /
   `QueryFailed`. **Absence of series is NEVER `Healthy`**; if the replay collapses them, fix that before
   believing any count.
6. **Check the arm was capable of a verdict** before reading a quiet result — `overfit-anomalies-lab-two-arms`
   is the procedure, and it applies to a replayed arm exactly as to a live one.

## What a replay cannot tell you

Say these in the report rather than leaving them to be assumed.

- **It cannot prove the chain.** A recording contains what the scrape captured; if the exporter was blind,
  the replay is blind in exactly the same way and looks calm. `AN-D8` — a channel bound to a permanently
  zero series — replays perfectly and detects nothing, for ever.
- **It cannot discover a fault shape nobody recorded.** `AN-F4`: the fixed-term step and the
  work-proportional one are the only regime that separates two candidate models, and until a recording
  contained one, no length of replay could break the tie.
- **It does not price the cost of an incident.** Openings per day and share-of-time-open answer different
  questions; the second is autocorrelated, so a day of cycles is roughly as many independent observations
  as there were episodes (`AN-A1`).
- **A statistically sound-looking result still needs `overfit-aiops-statistician`.** This skill produces
  numbers; it does not rule on whether they mean what they appear to.
