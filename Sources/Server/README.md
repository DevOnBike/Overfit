# DevOnBike.Overfit.Server

The **OpenAI protocol layer** for the [Overfit](https://github.com/DevOnBike/Overfit) in-process LLM
runtime. One host-agnostic implementation of the OpenAI endpoints, plus the request/response DTOs and
a source-generated `JsonSerializerContext`. Pure .NET, no ASP.NET Core dependency, Native-AOT friendly.

**This package contains no HTTP listener.** You bring the transport. Until 2026-12-26 this file
documented a type called `OverfitOpenAiServer` with `Serve(client, …)` and `Serve(pool, …)` overloads;
that type does not exist in the repository and the examples here did not compile. The orchestration it
described was unified into `ChatCompletionExchange` so that a console host and an ASP.NET host could
not drift apart, and the listener went with it.

## What you get

- **`ChatCompletionExchange.Handle(…)`** — the one implementation of `POST /v1/chat/completions`,
  shared by every host. It validates the request, maps sampling and `response_format` (JSON and
  JSON-Schema constrained decoding), replays history, runs streaming and non-streaming generation,
  computes `finish_reason`, and restores the baseline system turn.
- **`EmbeddingsExchange`** and **`SpeechExchange`** — the same treatment for `POST /v1/embeddings`
  and `POST /v1/audio/speech`.
- **`IOpenAiResponseSink`** — the only thing a host must implement. Four methods: `WriteBody`,
  `WriteBinary`, `BeginEventStream`, `WriteEvent`. Server-sent events for streaming go through the
  last two.
- **`IChatExchangeObserver`** — optional, for tracing and metrics.
- **`DevOnBike.Overfit.Server.OpenAi`** — the OpenAI request/response DTOs, the source-generated
  `OpenAiJsonContext`, host-agnostic `OpenAiChatMapping`, and `OpenApiDocument` for the contract.

## Usage

Implement the sink for your transport, then call the exchange:

```csharp
public static void Handle(
    ChatCompletionRequest? req,
    OverfitClient client,
    string modelName,
    string systemMessage,
    IOpenAiResponseSink sink,
    IChatExchangeObserver? observer = null,
    IClock? clock = null)
```

`req` may be `null` — a body that failed to parse is validated here, so every host rejects malformed
input identically rather than each inventing its own 400.

Load the client from `DevOnBike.Overfit`:

```csharp
using var client = OverfitClient.LoadGguf(@"C:\models\qwen2.5-3b-instruct-q4_k_m.gguf", mmap: true);
client.AddSystem("You are a concise assistant running locally in pure .NET.");
```

**Session lifetime is yours.** `Handle` neither rents from a pool nor holds a concurrency gate. A
session decodes one request at a time, and serializing access to it is the host's job. The handler only
resets the session afterwards so the next caller starts clean.

For concurrency, load N clients and pool them with `OverfitResourcePool<T>` from
`DevOnBike.Overfit.Serving`. They share the model weights via mmap — the OS page cache de-duplicates
them — so the extra cost is N× the KV cache, not N× the weights.

If you want a server rather than a protocol layer, use the `overfit serve` CLI command from
`DevOnBike.Overfit.Cli`: `overfit serve <model>` is one session, `overfit serve <model> --sessions 4`
builds the pool.

## Notes

The two paragraphs below are carried over unchanged, because they are the measured part of this
document and they did not depend on the type that was removed.

- **Throughput caveat (measured, honest):** each decode already parallelizes across all CPU cores, so on a
  single box N concurrent decodes *share* the cores — the pool buys **concurrency / fairness / load-shedding**
  (no head-of-line blocking, bounded queueing), **not** N× throughput. To trade latency for throughput, cap the
  per-session worker count (`OVERFIT_DECODE_WORKERS`) so N sessions × workers ≈ core count.
- The decode worker pool **parks when idle** (spin-then-park) — a server waiting for requests sits at ~0% CPU.

And two that belong to whatever host you build:

- Not included (add at your edge / reverse proxy): authentication, rate limiting, TLS. This package is
  the inference protocol, not a hardened public gateway.
- Load shedding, health reporting and binding are the host's concern. The CLI's `serve` rents a pooled
  session per request, waits for a free one, and sheds with **HTTP 503** rather than queueing
  unboundedly; an ASP.NET host does the same with a single-flight semaphore. Neither behaviour lives in
  this package.

## License

Dual-licensed: **AGPL-3.0-or-later** for open source; a **commercial license** is available for
closed-source / SaaS / regulated use — see `COMMERCIAL.md`.
