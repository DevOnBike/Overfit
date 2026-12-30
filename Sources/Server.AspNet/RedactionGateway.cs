// Copyright (c) 2026 DevOnBike.
// This file is part of DevonBike Overfit.
// DevonBike Overfit is licensed under the GNU AGPLv3.
// For commercial licensing options, contact: devonbike@gmail.com

using System.Text;
using System.Text.Json;
using DevOnBike.Overfit.Redaction;
using DevOnBike.Overfit.Server.OpenAi;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.Logging;

namespace DevOnBike.Overfit.Server
{
    /// <summary>
    /// LLM egress firewall — an OpenAI-compatible reverse proxy that redacts outbound PII/secrets from each request
    /// before it leaves the box, forwards it to an upstream LLM (injecting the gateway-held upstream key so clients
    /// never see it), restores the placeholders on the way back, and audits every redaction. "Change one base URL."
    ///
    /// <para><c>/v1/chat/completions</c>, streaming (SSE) and non-streaming, restore-on-response, BLOCK policy,
    /// JSON-lines audit. Runs on the AOT-ready Kestrel host (terminal middleware — no routing/reflection), so the
    /// gateway ships in the single self-contained binary alongside <c>overfit serve</c>.</para>
    /// </summary>
    public static class RedactionGateway
    {
        /// <summary>
        /// Binds Kestrel on <paramref name="host"/>:<paramref name="port"/> and proxies chat completions to
        /// <paramref name="upstreamBaseUrl"/> (e.g. <c>https://api.openai.com/v1</c>), redacting via
        /// <paramref name="redactor"/> and auditing via <paramref name="audit"/>. <paramref name="upstreamApiKey"/>
        /// is the gateway-held secret injected as the upstream <c>Authorization</c> — clients authenticate to the
        /// gateway, not the upstream. Blocks until <paramref name="cancellationToken"/> is cancelled (or the process
        /// stops).
        /// </summary>
        public static void Serve(
            string host,
            int port,
            string upstreamBaseUrl,
            string? upstreamApiKey,
            Redactor redactor,
            IRedactionAuditSink audit,
            RedactionPolicy policy,
            CancellationToken cancellationToken,
            IReadOnlyCollection<string>? clientKeys = null,
            bool scanResponses = false)
        {
            ArgumentException.ThrowIfNullOrEmpty(upstreamBaseUrl);
            ArgumentNullException.ThrowIfNull(redactor);
            ArgumentNullException.ThrowIfNull(audit);
            ArgumentNullException.ThrowIfNull(policy);

            var upstream = upstreamBaseUrl.TrimEnd('/');
            var auth = new GatewayClientAuth(clientKeys);

            using var http = new HttpClient
            {
                Timeout = TimeSpan.FromSeconds(120)
            };

            var builder = WebApplication.CreateSlimBuilder();
            builder.Logging.ClearProviders();
            var app = builder.Build();

            // Terminal middleware handles EVERY request — a transparent proxy needs no routing table, and this
            // keeps the whole path reflection-free for Native AOT.
            //
            // The delegate is asynchronous and no longer enables synchronous body IO. It used to be
            // `ctx => { EnableSynchronousIO(ctx); HandleRequest(...); return Task.CompletedTask; }` — a whole
            // proxied exchange, upstream call included, run to completion on the Kestrel thread that accepted
            // the request. See HandleRequestAsync for what that cost.
            app.Run(ctx => HandleRequestAsync(
                ctx, upstream, upstreamApiKey, redactor, audit, policy, auth, scanResponses, http));

            app.Urls.Add($"http://{host}:{port}");

            // OVERFIT039 suppressed for the three blocking calls in this method, with the reason the rule
            // asks for. `Serve` IS the synchronous entry point: it is called from a CLI command and blocks
            // for the lifetime of the process. Nothing here runs on a thread-pool thread that a
            // continuation could be waiting for, which is the deadlock the rule exists to prevent —
            // the hazard needs a pool thread blocked while the pool is saturated, and there is no pool
            // thread involved before the host has started. The request path, which DOES run on pool
            // threads, was fixed rather than suppressed: see ReadBody below.
#pragma warning disable OVERFIT039
            app.StartAsync(cancellationToken).GetAwaiter().GetResult();

            Console.WriteLine($"Redaction gateway listening on http://{host}:{port}");
            Console.WriteLine($"  → forwarding to {upstream}   (outbound PII/secrets redaction, audit on)");
            Console.WriteLine("  point your OpenAI client's base_url here; the real upstream key never leaves the gateway.");
            Console.WriteLine(auth.Enabled
                ? "  client authentication: ON (callers must present a configured gateway key)."
                : "  client authentication: OFF — any caller can reach this gateway. Set gateway keys before exposing it.");
            if (scanResponses)
            {
                Console.WriteLine("  response scanning: ON (model-generated secrets/PII masked on non-streaming responses).");
            }

            // Block until cancelled; with CancellationToken.None this waits for the lifetime of the process
            // (the test harness runs Serve on a background thread and lets it die at process end).
            try
            {
                Task.Delay(Timeout.Infinite, cancellationToken).GetAwaiter().GetResult();
            }
            catch (OperationCanceledException)
            {
                // graceful shutdown requested
            }

            app.StopAsync().GetAwaiter().GetResult();
#pragma warning restore OVERFIT039
        }

        /// <summary>
        /// Redacts every message's content in <paramref name="req"/> in place, returning the removed spans (for
        /// restoring the response) and per-category counts (for the audit). Pure — the testable core of the proxy.
        /// </summary>
        public static (List<RedactionMatch> Matches, Dictionary<string, int> Counts, bool Blocked, List<string> BlockedCategories) RedactRequest(
            ChatCompletionRequest req,
            Redactor redactor,
            RedactionPolicy policy)
        {
            ArgumentNullException.ThrowIfNull(req);
            ArgumentNullException.ThrowIfNull(redactor);
            ArgumentNullException.ThrowIfNull(policy);

            var matches = new List<RedactionMatch>();
            var counts = new Dictionary<string, int>(StringComparer.Ordinal);
            var blocked = false;
            var blockedCategories = new List<string>();

            foreach (var message in req.Messages)
            {
                if (string.IsNullOrEmpty(message.Content))
                {
                    continue;
                }

                var decision = redactor.Redact(message.Content, policy);

                if (decision.Blocked)
                {
                    blocked = true;
                    foreach (var category in decision.BlockedCategories)
                    {
                        if (!blockedCategories.Contains(category))
                        {
                            blockedCategories.Add(category);
                        }
                    }
                }

                if (decision.RedactedMatches.Count == 0)
                {
                    continue;
                }

                message.Content = decision.Text;
                foreach (var match in decision.RedactedMatches)
                {
                    matches.Add(match);
                    counts[match.Category] = counts.GetValueOrDefault(match.Category) + 1;
                }
            }

            return (matches, counts, blocked, blockedCategories);
        }

        /// <summary>Restores the original values for any placeholder a response echoed back (default policy).</summary>
        public static void RestoreResponse(ChatCompletionResponse response, IReadOnlyList<RedactionMatch> matches)
        {
            ArgumentNullException.ThrowIfNull(response);
            ArgumentNullException.ThrowIfNull(matches);

            if (matches.Count == 0)
            {
                return;
            }

            foreach (var choice in response.Choices)
            {
                if (choice.Message?.Content is { } content)
                {
                    choice.Message.Content = Redactor.Restore(content, matches);
                }
            }
        }

        /// <summary>
        /// Routes one proxied request.
        ///
        /// <para><b>This path is asynchronous, and it is the one place in the gateway where that is not a
        /// style question.</b> It used to run synchronously end to end on the Kestrel thread that accepted the
        /// request: <c>HttpClient.Send</c> to the upstream, then the response body read back, then the write
        /// to the caller. The <c>HttpClient</c> built in <see cref="Serve"/> carries a 120-second timeout, and
        /// the upstream is a language model — so each in-flight request held a request thread for the whole
        /// generation, up to two minutes of it, doing nothing but waiting on a socket. N concurrent callers
        /// held N threads. That is the cost OVERFIT040 names, in its worst form in this repository.</para>
        ///
        /// <para><b>Nothing here needs to be synchronous.</b> The gateway is a proxy: it reads frames from the
        /// upstream, rewrites them and forwards them. The synchronous callback that genuinely forces
        /// synchronous IO elsewhere in this assembly is the OpenAI server's decode loop
        /// (<c>AspNetResponseSink</c>), and the gateway does not use it — it writes to
        /// <c>HttpResponse.Body</c> directly. <c>EndpointHelpers.EnableSynchronousIO</c> is consequently no
        /// longer called on this path; every write below is awaited, and Kestrel's default (synchronous body
        /// IO disallowed) now holds for the gateway, so a synchronous write reintroduced here would throw
        /// rather than quietly work.</para>
        ///
        /// <para><b>What did NOT change:</b> the audit sink is still written synchronously — it implements
        /// <c>IRedactionAuditSink</c>, whose <c>Record</c> is void in Sources/Main, under a lock. One local
        /// append per redacting request, and the remaining synchronous island on this path.</para>
        /// </summary>
        private static async Task HandleRequestAsync(
            HttpContext ctx,
            string upstream,
            string? upstreamApiKey,
            Redactor redactor,
            IRedactionAuditSink audit,
            RedactionPolicy policy,
            GatewayClientAuth auth,
            bool scanResponses,
            HttpClient http)
        {
            try
            {
                var path = ctx.Request.Path.Value ?? string.Empty;
                var method = ctx.Request.Method;

                // /health is unauthenticated so liveness probes work without a key.
                if (method == "GET" && path == "/health")
                {
                    await WriteTextAsync(ctx.Response, StatusCodes.Status200OK, "ok", ctx.RequestAborted)
                        .ConfigureAwait(false);
                    return;
                }

                // Everything that proxies upstream requires a valid gateway client key (when auth is enabled).
                if (!auth.IsAuthorized(ctx.Request.Headers.Authorization))
                {
                    await WriteTextAsync(ctx.Response, StatusCodes.Status401Unauthorized,
                        "Unauthorized: present a valid gateway key as 'Authorization: Bearer <key>'. "
                        + "The gateway holds the real upstream key — clients authenticate to the gateway, not upstream.",
                        ctx.RequestAborted).ConfigureAwait(false);
                    return;
                }

                // Chat completions get the structured path (per-message redaction + streaming SSE restore).
                if (method == "POST" && path == "/v1/chat/completions")
                {
                    await HandleChatCompletionsAsync(
                        ctx, upstream, upstreamApiKey, redactor, audit, policy, scanResponses, http)
                        .ConfigureAwait(false);
                    return;
                }

                // Everything else (embeddings, legacy completions, models, future endpoints) goes through the
                // generic redacting proxy: JSON bodies are scanned + redacted (and restored on the response),
                // GETs and non-JSON bodies pass straight through. Keeps the firewall transparent without 404s.
                await HandleGenericProxyAsync(
                    ctx, upstream, upstreamApiKey, redactor, audit, policy, scanResponses, http)
                    .ConfigureAwait(false);
            }
            catch (OperationCanceledException) when (ctx.RequestAborted.IsCancellationRequested)
            {
                // THE CLIENT HUNG UP. Before 2026-12-30 this landed in the arm below and answered
                // 502 Bad Gateway, so a disconnect was recorded as an upstream failure - in a component whose
                // whole job is to sit between a client and an upstream and say which one broke. Nothing is
                // written here on purpose: the socket is gone, so there is no response to write.
                //
                // The filter is the whole fix, and it is not decoration. An upstream timeout ALSO arrives as
                // an OperationCanceledException (HttpClient.Timeout raises TaskCanceledException), and that
                // one is a real gateway failure that must still answer 502. ctx.RequestAborted is the only
                // signal that separates the two, so the arm is entered only when the client's own token
                // fired.
            }
            catch (Exception ex)
            {
#pragma warning disable OVERFIT048 // the inner catch below takes the cancellation DELIBERATELY - see its comment
                try
                {
                    await WriteTextAsync(ctx.Response, StatusCodes.Status502BadGateway,
                        $"gateway error: {ex.Message}", ctx.RequestAborted).ConfigureAwait(false);
                }
                catch
                {
                    // Client gone — nothing to do, and that includes the cancellation. This block is the
                    // last statement of a failed request: the only thing it could do with an
                    // OperationCanceledException is write a second response to the same dead socket. Letting
                    // it out would fault the request pipeline for a client that already left. Signed rather
                    // than filtered, because a filter here would have to RETHROW on the client-gone case,
                    // which is exactly the wrong direction.
                }
#pragma warning restore OVERFIT048
            }
        }

        private static async Task HandleChatCompletionsAsync(
            HttpContext ctx,
            string upstream,
            string? upstreamApiKey,
            Redactor redactor,
            IRedactionAuditSink audit,
            RedactionPolicy policy,
            bool scanResponses,
            HttpClient http)
        {
            var req = await JsonSerializer.DeserializeAsync(
                ctx.Request.Body, OpenAiJsonContext.Default.ChatCompletionRequest, ctx.RequestAborted)
                .ConfigureAwait(false);
            if (req == null)
            {
                await WriteTextAsync(ctx.Response, StatusCodes.Status400BadRequest, "invalid request body",
                    ctx.RequestAborted).ConfigureAwait(false);
                return;
            }

            // ── Detect + apply the policy across every message. ──
            var (matches, counts, blocked, blockedCategories) = RedactRequest(req, redactor, policy);

            // ── BLOCK policy: a forbidden category must never leave the box — refuse, don't forward. ──
            if (blocked)
            {
                await RespondBlockedAsync(ctx, audit, blockedCategories).ConfigureAwait(false);
                return;
            }

            var streaming = req.Stream == true;

            // ── Forward to the upstream, injecting the gateway-held key. ──
            var requestJson = JsonSerializer.Serialize(req, OpenAiJsonContext.Default.ChatCompletionRequest);

            using var upstreamRequest = new HttpRequestMessage(HttpMethod.Post, $"{upstream}/chat/completions")
            {
                Content = new StringContent(requestJson, Encoding.UTF8, "application/json")
            };
            ForwardRequestHeaders(ctx.Request, upstreamRequest);
            if (!string.IsNullOrEmpty(upstreamApiKey))
            {
                upstreamRequest.Headers.TryAddWithoutValidation("Authorization", $"Bearer {upstreamApiKey}");
            }

            // ── Audit (counts only — never the values). Recorded once per request, before the body streams back. ──
            if (matches.Count > 0)
            {
                audit.Record(new RedactionAuditEntry(
                    Guid.NewGuid().ToString("N"),
                    matches.Count,
                    counts));
            }

            if (streaming)
            {
                await StreamResponseAsync(
                    ctx, upstreamRequest, matches, redactor, policy, audit, scanResponses, http)
                    .ConfigureAwait(false);
                return;
            }

            using var upstreamResponse =
                await http.SendAsync(upstreamRequest, ctx.RequestAborted).ConfigureAwait(false);
            var responseJson = await ReadBodyAsync(upstreamResponse, ctx.RequestAborted).ConfigureAwait(false);

            // ── Response-side scan: mask any secret/PII the MODEL produced (run before restore, while the caller's
            //    own values are still placeholders, so only genuinely model-generated content is caught). ──
            if (scanResponses && upstreamResponse.IsSuccessStatusCode)
            {
                responseJson = ScanResponseBody(responseJson, redactor, policy, audit);
            }

            // ── Restore placeholders on the way back (default policy). ──
            if (matches.Count > 0 && upstreamResponse.IsSuccessStatusCode)
            {
                var response = JsonSerializer.Deserialize(responseJson, OpenAiJsonContext.Default.ChatCompletionResponse);
                if (response != null)
                {
                    RestoreResponse(response, matches);
                    responseJson = JsonSerializer.Serialize(response, OpenAiJsonContext.Default.ChatCompletionResponse);
                }
            }

            ForwardResponseHeaders(upstreamResponse, ctx.Response);
            await WriteRawAsync(ctx.Response, (int)upstreamResponse.StatusCode, responseJson, ctx.RequestAborted)
                .ConfigureAwait(false);
        }

        // Scans a raw response body for model-generated sensitive content, masks Redact/Block-category spans, and
        // audits what it masked (counts only). Returns the (possibly) masked body. Placeholders the request inserted
        // are inert here (they are not sensitive patterns) and are restored separately afterwards.
        private static string ScanResponseBody(string body, Redactor redactor, RedactionPolicy policy, IRedactionAuditSink audit)
        {
            var scan = redactor.ScanResponse(body, policy);
            if (scan.Matches.Count == 0)
            {
                return body;
            }

            AuditRedactions(audit, scan.Matches);
            return scan.Text;
        }

        /// <summary>
        /// Streams the upstream's Server-Sent-Events response back to the client. Each <c>data:</c> chunk's
        /// <c>delta.content</c> is (optionally) scanned for model-generated secrets via a per-choice
        /// <see cref="StreamingResponseScanner"/>, then fed through a per-choice <see cref="StreamingRestorer"/> so a
        /// placeholder split across SSE chunks is still restored. Both detect across chunk boundaries; the token
        /// stream is never fully buffered — chunks are rewritten and forwarded as they arrive.
        /// </summary>
        private static async Task StreamResponseAsync(
            HttpContext ctx,
            HttpRequestMessage upstreamRequest,
            IReadOnlyList<RedactionMatch> matches,
            Redactor redactor,
            RedactionPolicy policy,
            IRedactionAuditSink audit,
            bool scanResponses,
            HttpClient http)
        {
            var cancellationToken = ctx.RequestAborted;

            using var upstreamResponse = await http
                .SendAsync(upstreamRequest, HttpCompletionOption.ResponseHeadersRead, cancellationToken)
                .ConfigureAwait(false);

            var clientResponse = ctx.Response;
            clientResponse.StatusCode = (int)upstreamResponse.StatusCode;
            ForwardResponseHeaders(upstreamResponse, clientResponse);
            // Set the SSE-framing headers AFTER forwarding so the gateway's values win over any upstream duplicates.
            clientResponse.ContentType = "text/event-stream";
            clientResponse.Headers["Cache-Control"] = "no-cache";

            using var upstreamStream = await upstreamResponse.Content
                .ReadAsStreamAsync(cancellationToken).ConfigureAwait(false);
            using var reader = new StreamReader(upstreamStream, Encoding.UTF8);
            var output = clientResponse.Body;

            // Per choice index (usually one, but n>1 is legal): a response scanner (mask model-generated secrets) and
            // a restorer (re-hydrate the caller's own placeholders). The scanner runs first while the caller's values
            // are still placeholders, so only genuinely model-generated content is masked.
            var restorers = new Dictionary<int, StreamingRestorer>();
            var scanners = scanResponses ? new Dictionary<int, StreamingResponseScanner>() : null;

            // #pragma BOUND: ends when the upstream stream ends (ReadLineAsync returns null) or on the
            // [DONE] frame; the token aborts the read itself. This is the same bound the synchronous
            // read loop had — awaiting it does not add a way to spin.
            string? line;
            while ((line = await reader.ReadLineAsync(cancellationToken).ConfigureAwait(false)) != null)
            {
                if (!line.StartsWith("data:", StringComparison.Ordinal))
                {
                    // Comments / blank separators — forward verbatim to preserve SSE framing.
                    await WriteLineAsync(output, line, cancellationToken).ConfigureAwait(false);
                    continue;
                }

                var payload = line.Substring("data:".Length).TrimStart();

                if (payload == "[DONE]")
                {
                    // Release any held-back tails before closing the stream, then audit what the scanner masked.
                    await FlushStreamsAsync(output, scanners, restorers, cancellationToken).ConfigureAwait(false);
                    if (scanners != null)
                    {
                        AuditStreamScanned(audit, scanners);
                    }
                    await WriteLineAsync(output, "data: [DONE]", cancellationToken).ConfigureAwait(false);
                    await WriteLineAsync(output, string.Empty, cancellationToken).ConfigureAwait(false);
                    break;
                }

                if (matches.Count == 0 && !scanResponses)
                {
                    await WriteLineAsync(output, line, cancellationToken).ConfigureAwait(false);
                    await WriteLineAsync(output, string.Empty, cancellationToken).ConfigureAwait(false);
                    continue;
                }

                var rewritten = RewriteChunk(payload, matches, redactor, policy, scanners, restorers);
                await WriteLineAsync(output, "data: " + rewritten, cancellationToken).ConfigureAwait(false);
                await WriteLineAsync(output, string.Empty, cancellationToken).ConfigureAwait(false);
                await output.FlushAsync(cancellationToken).ConfigureAwait(false);
            }
        }

        // Scans (model secrets) then restores (caller placeholders) a single SSE chunk's delta content per choice,
        // returning the chunk re-serialized. Falls back to the raw payload if it is not a parseable chunk.
        private static string RewriteChunk(
            string payload,
            IReadOnlyList<RedactionMatch> matches,
            Redactor redactor,
            RedactionPolicy policy,
            Dictionary<int, StreamingResponseScanner>? scanners,
            Dictionary<int, StreamingRestorer> restorers)
        {
            ChatCompletionChunk? chunk;
            try
            {
                chunk = JsonSerializer.Deserialize(payload, OpenAiJsonContext.Default.ChatCompletionChunk);
            }
            catch (JsonException)
            {
                return payload;
            }

            if (chunk == null)
            {
                return payload;
            }

            foreach (var choice in chunk.Choices)
            {
                if (choice.Delta?.Content is not { Length: > 0 } content)
                {
                    continue;
                }

                if (scanners != null)
                {
                    if (!scanners.TryGetValue(choice.Index, out var scanner))
                    {
                        scanner = new StreamingResponseScanner(redactor, policy);
                        scanners[choice.Index] = scanner;
                    }
                    content = scanner.Push(content);
                }

                if (!restorers.TryGetValue(choice.Index, out var restorer))
                {
                    restorer = new StreamingRestorer(matches);
                    restorers[choice.Index] = restorer;
                }

                choice.Delta.Content = restorer.Push(content);
            }

            return JsonSerializer.Serialize(chunk, OpenAiJsonContext.Default.ChatCompletionChunk);
        }

        // Emits any text the scanners/restorers held back, as a final synthetic chunk per choice, before [DONE].
        // Per choice: flush the scanner (mask remaining model secrets) → feed through the restorer → flush it.
        private static async Task FlushStreamsAsync(
            Stream output,
            Dictionary<int, StreamingResponseScanner>? scanners,
            Dictionary<int, StreamingRestorer> restorers,
            CancellationToken cancellationToken)
        {
            foreach (var pair in restorers)
            {
                var restorer = pair.Value;
                var tail = string.Empty;

                if (scanners != null && scanners.TryGetValue(pair.Key, out var scanner))
                {
                    tail = restorer.Push(scanner.Flush());
                }

                tail += restorer.Flush();

                if (tail.Length == 0)
                {
                    continue;
                }

                var chunk = new ChatCompletionChunk
                {
                    Choices = [new ChatChoice { Index = pair.Key, Delta = new OpenAiMessage { Content = tail } }]
                };
                await WriteLineAsync(
                    output,
                    "data: " + JsonSerializer.Serialize(chunk, OpenAiJsonContext.Default.ChatCompletionChunk),
                    cancellationToken).ConfigureAwait(false);
                await WriteLineAsync(output, string.Empty, cancellationToken).ConfigureAwait(false);
            }
        }

        // Audits (counts only) everything the streaming scanners masked across the whole response.
        private static void AuditStreamScanned(IRedactionAuditSink audit, Dictionary<int, StreamingResponseScanner> scanners)
        {
            var masked = new List<RedactionMatch>();
            foreach (var scanner in scanners.Values)
            {
                masked.AddRange(scanner.MaskedMatches);
            }

            AuditRedactions(audit, masked);
        }

        private static async Task WriteLineAsync(Stream output, string text, CancellationToken cancellationToken)
        {
            var bytes = Encoding.UTF8.GetBytes(text + "\n");
            await output.WriteAsync(bytes, cancellationToken).ConfigureAwait(false);
        }

        /// <summary>
        /// Transparent redacting proxy for every endpoint other than chat completions (embeddings, legacy
        /// completions, <c>/v1/models</c>, anything future). A JSON request body is scanned with the policy: a
        /// blocked category is refused (403, nothing forwarded), otherwise sensitive spans are redacted before the
        /// body leaves the box and restored in the response. GETs and non-JSON bodies (e.g. multipart audio) pass
        /// through untouched so they are not corrupted. The gateway's own client-auth header is never forwarded;
        /// only the upstream key is injected.
        /// </summary>
        private static async Task HandleGenericProxyAsync(
            HttpContext ctx,
            string upstream,
            string? upstreamApiKey,
            Redactor redactor,
            IRedactionAuditSink audit,
            RedactionPolicy policy,
            bool scanResponses,
            HttpClient http)
        {
            var cancellationToken = ctx.RequestAborted;
            var request = ctx.Request;
            var method = request.Method;
            var targetUrl = BuildUpstreamUrl(upstream, request.Path.Value ?? "/") + (request.QueryString.Value ?? string.Empty);

            using var upstreamRequest = new HttpRequestMessage(new HttpMethod(method), targetUrl);

            IReadOnlyList<RedactionMatch> matches = [];
            var carriesBody = method is "POST" or "PUT" or "PATCH";

            if (carriesBody)
            {
                string body;
                using (var reader = new StreamReader(request.Body, Encoding.UTF8))
                {
                    body = await reader.ReadToEndAsync(cancellationToken).ConfigureAwait(false);
                }

                var contentType = request.ContentType ?? "application/octet-stream";
                var isJson = contentType.Contains("json", StringComparison.OrdinalIgnoreCase);

                if (isJson && body.Length > 0)
                {
                    // Redact the raw JSON body as text — placeholders ([REDACTED_…]) are JSON-string-safe, and
                    // Restore re-hydrates them on any response shape by exact token replacement.
                    var decision = redactor.Redact(body, policy);
                    if (decision.Blocked)
                    {
                        await RespondBlockedAsync(ctx, audit, decision.BlockedCategories).ConfigureAwait(false);
                        return;
                    }

                    body = decision.Text;
                    matches = decision.RedactedMatches;
                    AuditRedactions(audit, matches);
                }

                upstreamRequest.Content = new StringContent(body, Encoding.UTF8, isJson ? "application/json" : contentType);
            }

            ForwardRequestHeaders(request, upstreamRequest);
            if (!string.IsNullOrEmpty(upstreamApiKey))
            {
                upstreamRequest.Headers.TryAddWithoutValidation("Authorization", $"Bearer {upstreamApiKey}");
            }

            using var upstreamResponse =
                await http.SendAsync(upstreamRequest, cancellationToken).ConfigureAwait(false);
            var responseBody = await ReadBodyAsync(upstreamResponse, cancellationToken).ConfigureAwait(false);

            // Response-side scan (model-generated leaks), then restore the caller's own placeholders — same order as
            // the chat path: scan first while originals are still placeholders, restore second.
            if (scanResponses && upstreamResponse.IsSuccessStatusCode)
            {
                responseBody = ScanResponseBody(responseBody, redactor, policy, audit);
            }

            if (matches.Count > 0 && upstreamResponse.IsSuccessStatusCode)
            {
                responseBody = Redactor.Restore(responseBody, matches);
            }

            ForwardResponseHeaders(upstreamResponse, ctx.Response);
            var responseContentType = upstreamResponse.Content.Headers.ContentType?.ToString() ?? "application/json";
            await WriteRawAsync(
                ctx.Response, (int)upstreamResponse.StatusCode, responseBody, responseContentType, cancellationToken)
                .ConfigureAwait(false);
        }

        // Maps an incoming gateway path to the upstream URL. The upstream base already ends in the version segment
        // (e.g. .../v1), so a "/v1/…" request path has its "/v1" stripped before being appended.
        private static string BuildUpstreamUrl(string upstream, string path)
        {
            var sub = path.StartsWith("/v1/", StringComparison.Ordinal) ? path.Substring("/v1".Length) : path;
            return upstream + sub;
        }

        // Headers never forwarded upstream: the caller's gateway key (the real upstream key is injected instead),
        // hop-by-hop framing headers, and content/encoding headers owned by the rewritten body. Accept-Encoding is
        // dropped so the upstream replies in identity encoding — the body is read and re-serialized as text.
        private static readonly HashSet<string> NonForwardableRequestHeaders = new(StringComparer.OrdinalIgnoreCase)
        {
            "Host", "Authorization", "Content-Length", "Content-Type", "Connection", "Keep-Alive",
            "Proxy-Connection", "Proxy-Authorization", "Transfer-Encoding", "Upgrade", "TE", "Trailer",
            "Expect", "Accept-Encoding",
        };

        // Upstream response headers the gateway sets itself, or that describe a body we re-encode as identity text.
        private static readonly HashSet<string> NonForwardableResponseHeaders = new(StringComparer.OrdinalIgnoreCase)
        {
            "Content-Length", "Content-Type", "Content-Encoding", "Transfer-Encoding", "Connection",
            "Keep-Alive", "Trailer", "Upgrade",
        };

        // Passes the caller's request headers (OpenAI-Beta, OpenAI-Organization/Project, X-*, User-Agent, Accept, …)
        // through to the upstream so client features keep working — minus the security/framing denylist. The client's
        // Authorization (its gateway key) is dropped here; the real upstream key is injected separately by the caller.
        /// <summary>
        /// Reads an upstream response body.
        ///
        /// <para><b>Two earlier shapes, and why this is the third.</b> It was
        /// <c>ReadAsStringAsync().GetAwaiter().GetResult()</c> — blocking the request thread on a task whose
        /// continuation may itself need a thread, which under a saturated pool is a stall with no exception
        /// (OVERFIT039). That was repaired to a genuinely synchronous <c>ReadAsStream</c> + <c>ReadToEnd</c>,
        /// correct in isolation but still a synchronous island: it held the request thread for the whole body
        /// read (OVERFIT040). Now the caller is asynchronous all the way up, so this simply awaits.</para>
        ///
        /// <para><b>The behaviour difference from <c>ReadAsStringAsync</c> is kept deliberately.</b> That
        /// method honours a <c>charset</c> from the Content-Type header; this decodes as UTF-8 with BOM
        /// detection. Both endpoints here speak JSON, which RFC 8259 requires to be UTF-8, so the difference
        /// cannot bite on a conforming upstream — and a non-conforming one would already be mangled
        /// downstream where the body is parsed as JSON. Keeping the explicit decoder keeps that decision
        /// visible rather than inheriting whatever header the upstream sent.</para>
        /// </summary>
        private static async Task<string> ReadBodyAsync(
            HttpResponseMessage response, CancellationToken cancellationToken)
        {
            var stream = await response.Content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false);
            using var reader = new StreamReader(stream, Encoding.UTF8, detectEncodingFromByteOrderMarks: true);

            return await reader.ReadToEndAsync(cancellationToken).ConfigureAwait(false);
        }

        private static void ForwardRequestHeaders(HttpRequest src, HttpRequestMessage dst)
        {
            foreach (var header in src.Headers)
            {
                if (NonForwardableRequestHeaders.Contains(header.Key))
                {
                    continue;
                }

                dst.Headers.TryAddWithoutValidation(header.Key, header.Value.ToArray());
            }
        }

        // Passes upstream response headers (x-request-id, x-ratelimit-*, openai-*, …) back to the caller so clients
        // can see rate limits and request ids — minus headers the gateway manages itself.
        private static void ForwardResponseHeaders(HttpResponseMessage upstream, HttpResponse client)
        {
            CopyResponseHeaders(upstream.Headers, client);
            if (upstream.Content != null)
            {
                CopyResponseHeaders(upstream.Content.Headers, client);
            }
        }

        private static void CopyResponseHeaders(System.Net.Http.Headers.HttpHeaders headers, HttpResponse client)
        {
            foreach (var header in headers)
            {
                if (NonForwardableResponseHeaders.Contains(header.Key))
                {
                    continue;
                }

                try
                {
                    client.Headers[header.Key] = string.Join(", ", header.Value);
                }
                catch (InvalidOperationException)
                {
                    // Restricted header Kestrel manages itself — skip it.
                }
            }
        }

        // Records a redaction audit entry (per-category counts only — never the values).
        private static void AuditRedactions(IRedactionAuditSink audit, IReadOnlyList<RedactionMatch> matches)
        {
            if (matches.Count == 0)
            {
                return;
            }

            var counts = new Dictionary<string, int>(StringComparer.Ordinal);
            foreach (var match in matches)
            {
                counts[match.Category] = counts.GetValueOrDefault(match.Category) + 1;
            }

            audit.Record(new RedactionAuditEntry(
                Guid.NewGuid().ToString("N"), matches.Count, counts));
        }

        // Refuses a request whose payload carried a Block-policy category: 403, audit the blocked category, no forward.
        private static async Task RespondBlockedAsync(
            HttpContext ctx, IRedactionAuditSink audit, IReadOnlyList<string> blockedCategories)
        {
            var blockCounts = new Dictionary<string, int>(StringComparer.Ordinal);
            foreach (var category in blockedCategories)
            {
                blockCounts["BLOCKED:" + category] = 1;
            }
            audit.Record(new RedactionAuditEntry(
                Guid.NewGuid().ToString("N"), blockedCategories.Count, blockCounts));

            await WriteTextAsync(ctx.Response, StatusCodes.Status403Forbidden,
                $"Request refused by the redaction gateway: it contains forbidden category(ies) "
                + $"[{string.Join(", ", blockedCategories)}] that must not leave the box. Nothing was forwarded.",
                ctx.RequestAborted).ConfigureAwait(false);
        }

        private static Task WriteRawAsync(
            HttpResponse response, int status, string json, CancellationToken cancellationToken)
        {
            return WriteRawAsync(response, status, json, "application/json", cancellationToken);
        }

        private static async Task WriteRawAsync(
            HttpResponse response, int status, string body, string contentType, CancellationToken cancellationToken)
        {
            var bytes = Encoding.UTF8.GetBytes(body);
            response.StatusCode = status;
            response.ContentType = contentType;
            response.ContentLength = bytes.Length;
            await response.Body.WriteAsync(bytes, cancellationToken).ConfigureAwait(false);
        }

        private static async Task WriteTextAsync(
            HttpResponse response, int status, string text, CancellationToken cancellationToken)
        {
            var bytes = Encoding.UTF8.GetBytes(text);
            response.StatusCode = status;
            response.ContentType = "text/plain";
            response.ContentLength = bytes.Length;
            await response.Body.WriteAsync(bytes, cancellationToken).ConfigureAwait(false);
        }
    }
}
