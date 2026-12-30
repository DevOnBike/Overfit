// Copyright (c) 2026 DevOnBike.
// This file is part of DevonBike Overfit.
// DevonBike Overfit is licensed under the GNU AGPLv3.
// For commercial licensing options, contact: devonbike@gmail.com

using System.Text;
using DevOnBike.Overfit.LanguageModels.Chat;
using DevOnBike.Overfit.LanguageModels.Contracts;

namespace DevOnBike.Overfit.Tests.LanguageModels.Chat
{
    /// <summary>
    /// Cancellation of the DECODE LOOP itself, against fakes (no model).
    ///
    /// <para><b>Why these exist.</b> Until 2026-12-30 nothing here could stop a generation once it started.
    /// The server passed <c>HttpContext.RequestAborted</c> as far as the resource-pool rent and no further -
    /// <c>ChatCompletionExchange</c> did not take a token at all, and <c>OverfitClient.SendAsync</c> handed
    /// its token to <c>Task.Run</c>, which only prevents the work from STARTING. A client that hung up
    /// mid-stream left the CPU producing every remaining token into a dead socket, and the comment on
    /// <c>SendAsync</c> said so in writing.</para>
    ///
    /// <para><b>What a passing suite would have claimed without these.</b> The token now reaches the loop,
    /// and a cancellation path that is never exercised is indistinguishable from one that was never wired -
    /// the same silence-versus-health confusion this repository spends its time removing. These arms drive
    /// the loop with a fake session that cancels itself after a known number of tokens, so the stop is
    /// counted rather than assumed.</para>
    /// </summary>
    public sealed class ChatSessionCancellationTests
    {
        private static readonly GenerationOptions Opts = new(
            maxNewTokens: 64, maxContextLength: 256, sampling: default, stopOnEndOfTextToken: true);

        /// <summary>
        /// The decisive arm. The fake cancels itself as it hands over its 5th token; the loop is allowed 64.
        /// The 5th token is sampled and then DROPPED, because the check sits at the head of the emit hook -
        /// a caller who cancelled is not waiting for one more delta.
        /// </summary>
        [Fact]
        public void CancellationMidGenerationStopsTheLoopAtTheNextToken()
        {
            using var cts = new CancellationTokenSource();
            var session = new CancellingSession(cts, cancelAtToken: 5);
            var chat = NewChat(session);

            var reply = chat.Send("hi", in Opts, onText: null, constraint: null, cancellationToken: cts.Token);

            Assert.Equal(5, session.Produced);
            Assert.Equal(4, reply.Length);
            Assert.Equal(new string('a', 4), reply);
            Assert.Equal(4, chat.LastStats.GeneratedTokens);
        }

        /// <summary>
        /// The streaming callback sees exactly the deltas that were emitted, and none after the stop. This
        /// is the arm that matters for an SSE host: a delta written after cancellation is a write to a
        /// socket that is already closed.
        /// </summary>
        [Fact]
        public void NoDeltaIsStreamedAfterTheStop()
        {
            using var cts = new CancellationTokenSource();
            var session = new CancellingSession(cts, cancelAtToken: 3);
            var chat = NewChat(session);
            var deltas = new List<string>();

            chat.Send("hi", in Opts, onText: deltas.Add, constraint: null, cancellationToken: cts.Token);

            Assert.Equal(2, deltas.Count);
            Assert.Equal(3, session.Produced);
        }

        /// <summary>
        /// The documented granularity, pinned rather than described. A token cancelled BEFORE the call still
        /// costs one forward pass: the check is per generated token, and the loop samples before it emits.
        /// There is no pre-loop exit, and this arm is what stops that from being discovered later as a
        /// surprise.
        /// </summary>
        [Fact]
        public void AnAlreadyCancelledTokenCostsExactlyOneToken()
        {
            using var cts = new CancellationTokenSource();
            cts.Cancel();
            var session = new CancellingSession(cts, cancelAtToken: int.MaxValue);
            var chat = NewChat(session);

            var reply = chat.Send("hi", in Opts, onText: null, constraint: null, cancellationToken: cts.Token);

            Assert.Equal(string.Empty, reply);
            Assert.Equal(1, session.Produced);
        }

        /// <summary>
        /// A cancelled generation returns the partial text; it does NOT throw. That is the engine's
        /// contract, and it is the right one for a reply whose reader has left - an exception would force
        /// every host into the broad catch that this repository has already had to correct once.
        /// </summary>
        [Fact]
        public void ACancelledGenerationDoesNotThrow()
        {
            using var cts = new CancellationTokenSource();
            var session = new CancellingSession(cts, cancelAtToken: 2);
            var chat = NewChat(session);

            var exception = Record.Exception(
                () => chat.Send("hi", in Opts, onText: null, constraint: null, cancellationToken: cts.Token));

            Assert.Null(exception);
        }

        /// <summary>
        /// The partial reply is still recorded as the assistant turn. The session stays a well-formed
        /// conversation, which is what lets a host reuse it for the next caller after a reset.
        /// </summary>
        [Fact]
        public void TheCancelledReplyIsStillAppendedToTheHistory()
        {
            using var cts = new CancellationTokenSource();
            var session = new CancellingSession(cts, cancelAtToken: 4);
            var chat = NewChat(session);

            chat.Send("hi", in Opts, onText: null, constraint: null, cancellationToken: cts.Token);

            Assert.Equal(2, chat.History.Count);
            Assert.Equal("assistant", chat.History[1].Role);
            Assert.Equal(new string('a', 3), chat.History[1].Content);
        }

        /// <summary>
        /// <c>Complete</c> honours the token on the same terms. It is a separate entry point with its own
        /// one-shot prompt assembly, so it needs its own arm.
        /// </summary>
        [Fact]
        public void CompleteHonoursTheTokenToo()
        {
            using var cts = new CancellationTokenSource();
            var session = new CancellingSession(cts, cancelAtToken: 5);
            var chat = NewChat(session);

            var reply = chat.Complete("hi", in Opts, onText: null, constraint: null, cancellationToken: cts.Token);

            Assert.Equal(5, session.Produced);
            Assert.Equal(4, reply.Length);
        }

        /// <summary>
        /// The regression guard for the SHORTER overload. The token-taking method is an overload rather than
        /// a defaulted parameter, so the four-argument form must keep behaving exactly as it did - 73 of the
        /// 74 call sites in this repository use it and none of them was touched.
        /// </summary>
        [Fact]
        public void TheOverloadWithoutATokenGeneratesTheWholeReply()
        {
            using var cts = new CancellationTokenSource();
            var session = new CancellingSession(cts, cancelAtToken: int.MaxValue, limit: 6);
            var chat = NewChat(session);

            var reply = chat.Send("hi", in Opts);

            Assert.Equal(new string('a', 6), reply);
            Assert.Equal(7, session.Produced);          // 6 tokens, then the end-of-text token
        }

        /// <summary>
        /// A token that CAN be cancelled but never is must not shorten anything. Without this arm, a check
        /// written the wrong way round - stopping when the token is live rather than when it fired - would
        /// pass every other arm here.
        /// </summary>
        [Fact]
        public void ALiveButUnfiredTokenChangesNothing()
        {
            using var cts = new CancellationTokenSource();
            var session = new CancellingSession(cts, cancelAtToken: int.MaxValue, limit: 6);
            var chat = NewChat(session);

            var reply = chat.Send("hi", in Opts, onText: null, constraint: null, cancellationToken: cts.Token);

            Assert.Equal(new string('a', 6), reply);
        }

        private static ChatSession NewChat(ISlmSession session)
            => new(session, new CharTokenizer(), new ChatTemplate(ChatTemplateFormat.ChatML));

        /// <summary>
        /// Emits <c>'a'</c> for every token asked of it, and cancels <paramref name="cancelAtToken"/> tokens
        /// in - from INSIDE the generation, which is the only way to reproduce a client that disappears
        /// mid-stream without a timing race. <c>limit</c> caps the run with an end-of-text token so the
        /// no-cancellation arms terminate without relying on <c>MaxNewTokens</c>.
        /// </summary>
        private sealed class CancellingSession : ISlmSession
        {
            private readonly CancellationTokenSource _cts;
            private readonly int _cancelAtToken;
            private readonly int _limit;

            public CancellingSession(CancellationTokenSource cts, int cancelAtToken, int limit = int.MaxValue)
            {
                _cts = cts;
                _cancelAtToken = cancelAtToken;
                _limit = limit;
            }

            /// <summary>How many tokens the loop actually asked for. The number these tests are about.</summary>
            public int Produced { get; private set; }

            public int CurrentPosition { get; private set; }

            public int MaxContextLength => 4096;

            public int VocabularySize => 0x10000;

            public bool HasKeyValueCache => true;

            public void Reset()
            {
            }

            public void Reset(ReadOnlySpan<int> promptTokens) => CurrentPosition = promptTokens.Length;

            public int GenerateNextToken(in SamplingOptions sampling)
            {
                CurrentPosition++;
                Produced++;

                if (Produced >= _cancelAtToken)
                {
                    _cts.Cancel();
                }

                return Produced > _limit ? -1 : 'a';
            }

            public int Generate(ReadOnlySpan<int> promptTokens, Span<int> outputTokens, in GenerationOptions options)
                => throw new NotSupportedException();

            public void GetLastLogits(Span<float> destination) => throw new NotSupportedException();

            public void Dispose()
            {
            }
        }

        private sealed class CharTokenizer : ITokenizer
        {
            public int VocabularySize => 0x10000;

            public int EndOfTextTokenId => -1;

            public int UnknownTokenId => 0;

            public bool SupportsZeroAllocationEncode => true;

            public bool SupportsZeroAllocationDecode => true;

            public int CountTokens(ReadOnlySpan<char> text) => text.Length;

            public int Encode(ReadOnlySpan<char> text, Span<int> destination)
            {
                for (var i = 0; i < text.Length; i++)
                {
                    destination[i] = text[i];
                }

                return text.Length;
            }

            public int Decode(ReadOnlySpan<int> tokens, Span<char> destination)
            {
                for (var i = 0; i < tokens.Length; i++)
                {
                    destination[i] = (char)tokens[i];
                }

                return tokens.Length;
            }

            public string DecodeToString(ReadOnlySpan<int> tokens)
            {
                var sb = new StringBuilder(tokens.Length);

                foreach (var t in tokens)
                {
                    sb.Append((char)t);
                }

                return sb.ToString();
            }
        }
    }
}
