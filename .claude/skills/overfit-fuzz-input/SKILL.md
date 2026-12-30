---
name: overfit-fuzz-input
description: Feed a parser deliberately malformed input and require it to fail cleanly — truncation, a corrupted length, an absurd count, an invalid enum, a duplicated section, a negative or overflowing dimension. Use before shipping any loader, decoder or wire-format reader, and whenever a parser reads a file a user did not write. A security review reasons about the code; this runs bytes through it, and the two do not substitute for each other.
model: opus
color: red
---

# Run bytes through it — a review is not a test

`overfit-ciso` reads a parser and reasons about it. **This runs malformed input through it and watches what
happens.** The difference is not academic: every defect below was found by execution or by exhaustive
enumeration, and none of them by reading.

## Why this is a procedure here and not a nice idea

- **`NR-5` — a crash-class underflow in `Mp3Decoder.cs:531`**: `pos -= 4` unbounded, reaching `_is[-4]`.
  The reproduction frame was derived **twice independently** — a Python re-implementation and the
  side-info field table — and matched byte for byte before the fix was believed.
- **Two unbounded walks that could kill the host**, in GGUF and in `tokenizer.json` parsing, found by the
  NASA-rules sweep. A malformed file that makes a loader loop for ever is a denial of service against
  whoever loads it.
- **And the counter-case, which is why this skill insists on the difference between "unproven" and
  "unreachable":** the second `NR-5` finding — an unbounded walk in `Mp3Huffman` — was **REFUTED by
  exhaustive proof**, not by a fuzz run that happened not to hit it. Every reachable `point` in all 34
  tables satisfies `max_point == treelen - 1` exactly, so the outer bound is dead code. **A fuzz campaign
  that finds nothing proves nothing; an enumeration that covers the domain proves something.** Prefer the
  proof where the domain is small enough to enumerate.

## The surface, in order of what a stranger can hand you

Everything here reads bytes somebody else produced:

| family | files |
|---|---|
| GGUF | `GgufReader`, `GgufLlamaLoader` |
| safetensors | `SafetensorsReader`, `ShardedSafetensorsReader`, `SafetensorsGpt2Loader`, `SafetensorsLlamaLoader`, `BertSafetensorsLoader` |
| ONNX (hand-rolled protobuf — no `Google.Protobuf` here) | `Sources/Main/Onnx/**`, plus `OnnxExternalData` and its `.data` sidecars |
| tokenizer metadata | `tokenizer.json`, `LlamaConfigReader`, `BertConfigReader` |
| audio | `WavReader`, `Mp3Reader`, `Mp3BitReader` |
| wire and cluster input | HTTP request parsing, Prometheus query responses, Kubernetes JSON, RAG ingestion |

## The corpus — deterministic, not random

**Start from a valid file and damage it in named ways.** A named mutation is reproducible, minimisable and
reportable; a random one is a lottery ticket you cannot re-run. Random mutation is worth adding *after*
these, never instead.

1. **Truncate** — at every structural boundary: mid-header, mid-length-prefix, mid-payload, and at exactly
   `len - 1`.
2. **Corrupt a length** — larger than the file, larger than `int.MaxValue`, negative, and **zero where zero
   is a sentinel**. The last one is not hypothetical: in `OnnxProtoParser` a `length == 0` on external data
   means *"read to the end"*, so an unparseable length is not ignored — it is **acted on as an
   instruction**.
3. **Absurd counts** — a tensor count, vocabulary size or dimension of `int.MaxValue`, which turns an
   innocent `new T[count]` into an OOM or a multi-hour allocation.
4. **Invalid enum / unknown type tag** — including a value one past the last valid one.
5. **Duplicate a section**, and **omit a required one**.
6. **Negative or overflowing dimensions** — `w * h * c` that overflows `int` is `OVERFIT028`'s whole
   subject, and a parser is where the attacker controls all three.
7. **Encoding traps** — a UTF-8 string with a lone surrogate or an embedded NUL, and a path with `..`.

## What "fails cleanly" means, and it is the point of the exercise

The parser does **not** have to accept the file. It has to fail in a way the caller can survive:

- **A named exception, not a crash.** `OverfitFormatException` for malformed data — the hierarchy exists
  for this — never an unhandled `IndexOutOfRangeException`, `AccessViolation`, or a silent wrong answer.
- **Bounded work.** No unbounded loop, no allocation proportional to an attacker-chosen number without a
  ceiling. This is `OVERFIT022`/`OVERFIT023` territory: name the bound.
- **No partial state left behind** — a half-loaded model must not be usable, and a pooled buffer must go
  back.
- **The message names the file and the offset.** A parser that says "invalid format" and nothing else turns
  a five-minute diagnosis into an afternoon.

**A hang is worse than a throw and must be reported as the more serious result.** It has no message, it
blocks whatever is behind it, and `MS-4` recorded exactly that: an unbounded wait HUNG instead of failing
under the regression it existed to catch.

## Running it

- **Fixtures are bytes, generated by code, in `Tests/test_fixtures/`** — never a checked-in multi-MB binary
  where a builder would do. Build the valid file in the test, damage a copy, assert the failure.
- **One mutation per test**, named after the damage. A test that applies three mutations tells you nothing
  about which one was caught.
- **Bound every run.** A parser fuzz test that hangs will hang the suite, and this repository's rule is
  that every wait is bounded.
- **Keep it in the fast suite if it is fast**; put a campaign behind `[LongFact]`. A corpus of a few hundred
  named mutations over a small valid file costs milliseconds and belongs in `dotnet test`.
- **Mutate the FIX afterwards** (`overfit-mutate`): break the new bound and prove the new test goes red.
  Without that, a parser test that passes proves the parser did not crash on the day you wrote it.

## Reporting

Say which families you covered **and which you did not** — an untested parser and a clean one look
identical in a report that lists only findings. For each finding: the mutation, the observed behaviour, the
class of failure (crash / hang / silent wrong answer / unbounded allocation), and whether it is reachable
from a file a user would actually be handed. **Do not disclose an unfixed parser vulnerability anywhere
public** — that is `overfit-ciso`'s embargo rule and it applies to anything found here.
