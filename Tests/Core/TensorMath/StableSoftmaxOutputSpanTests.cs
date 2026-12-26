// Copyright (c) 2026 DevOnBike.
// This file is part of DevonBike Overfit.
// DevonBike Overfit is licensed under the GNU AGPLv3.
// For commercial licensing options, contact: devonbike@gmail.com

using DevOnBike.Overfit.DeepLearning;
using DevOnBike.Overfit.Inference;
using DevOnBike.Overfit.Inference.Contracts;
using DevOnBike.Overfit.Licensing;
using Ops = DevOnBike.Overfit.Ops;

namespace DevOnBike.Overfit.Tests.Core.TensorMath
{
    /// <summary>
    /// <para><c>StableSoftmax</c> must read and write exactly <c>input.Length</c> elements of the
    /// destination span, and must ignore whatever follows. Before 2026-12-26 it did not: it took the
    /// WHOLE destination into a local and then summed it, so every element past the input length
    /// entered the denominator. Every returned probability was wrong and nothing threw.</para>
    ///
    /// <para><b>The arithmetic, because the defect is not obvious from the shape of the code.</b>
    /// <c>Subtract(input, maxVal, shifted)</c> writes <c>input.Length</c> elements, because
    /// <c>TensorPrimitives</c> requires only that the destination is large ENOUGH. The next two calls,
    /// <c>Exp(shifted, shifted)</c> and <c>Sum(shifted)</c>, run over <c>shifted.Length</c> — the whole
    /// destination. A freshly allocated buffer is zero-filled, and <c>exp(0)</c> is 1, so a 64-element
    /// buffer holding a 10-class result added 54 to a denominator that should have summed ten terms.
    /// The result is not subtly wrong; it is wrong by a factor of roughly six, and it still looks like a
    /// probability vector because every element is positive and small. The red arm of these tests
    /// measured it: 0.0349 for a fresh buffer, 0.1087 through the engine, and 8.4e-07 against an
    /// expected 0.18862 when the tail held 9.0.</para>
    ///
    /// <para><b>Why a too-large buffer is a thing callers really pass.</b>
    /// <c>InferenceEngine.Run</c> rejects an output span that is too SMALL and accepts one that is too
    /// large — <c>Inference/InferenceEngine.cs</c> tests <c>output.Length &lt; requiredOutputLength</c>
    /// and nothing else. <c>Sequential</c> then hands that span to the last module unsliced, and
    /// <c>SoftmaxActivation.ForwardInference</c> passes it straight through. So a caller who reuses one
    /// 64-float scratch buffer across several models, or who rounds a buffer up to a power of two, got
    /// silently wrong probabilities out of the documented public entry point.</para>
    ///
    /// <para><b>The two safe call sites, named so nobody "fixes" them.</b>
    /// <c>SoftmaxActivation.Forward</c> slices both spans to <c>outputSize</c> per batch row, and
    /// <c>TensorMath.Attention</c> passes the same span as source and destination. Neither could ever
    /// trigger this. The defect reached production through <c>ForwardInference</c> alone.</para>
    ///
    /// <para>No test referenced <c>StableSoftmax</c> before this file. That is why a public function
    /// with this defect survived.</para>
    /// </summary>
    public sealed class StableSoftmaxOutputSpanTests
    {
        private const int Classes = 10;
        private const int OversizedBuffer = 64;

        /// <summary>Logits with a clear winner and a clear spread, so a wrong denominator cannot hide.</summary>
        private static readonly float[] Logits =
            [2.0f, 1.0f, 0.1f, -0.5f, 3.0f, 0.0f, -1.0f, 0.25f, 1.5f, -2.0f];

        [Fact]
        public void StableSoftmax_SumsToOne_WhenOutputSpanIsExactlyTheInputLength()
        {
            // CONTROL ARM. This passed before the fix as well. It is here so that a failure of the two
            // tests below is a statement about the oversized case and not about a broken fixture.
            var output = new float[Classes];

            Ops.TensorMath.StableSoftmax(Logits, output);

            var sum = 0.0;

            for (var i = 0; i < Classes; i++)
            {
                sum += output[i];
            }

            Assert.Equal(1.0, sum, 5);
        }

        [Fact]
        public void StableSoftmax_SumsToOne_WhenOutputSpanIsLongerThanTheInput()
        {
            // A freshly allocated buffer is enough to trigger the defect: the 54 trailing zeros each
            // became exp(0) == 1 in the denominator. Before the fix this summed to 0.0349, measured.
            var output = new float[OversizedBuffer];

            Ops.TensorMath.StableSoftmax(Logits, output);

            var sum = 0.0;

            for (var i = 0; i < Classes; i++)
            {
                sum += output[i];
            }

            Assert.Equal(1.0, sum, 5);
        }

        [Fact]
        public void StableSoftmax_MatchesTheExactSoftmax_WhenTheBufferTailHoldsStaleValues()
        {
            // A reused scratch buffer is the realistic case, and it is worse than a fresh one: the tail
            // holds whatever the previous call left there. Large stale values make exp() dominate the
            // denominator completely and drive every real probability towards zero.
            var output = new float[OversizedBuffer];

            for (var i = Classes; i < OversizedBuffer; i++)
            {
                output[i] = 9.0f;
            }

            Ops.TensorMath.StableSoftmax(Logits, output);

            var expected = ReferenceSoftmax(Logits);

            for (var i = 0; i < Classes; i++)
            {
                Assert.Equal(expected[i], output[i], 5);
            }
        }

        [Fact]
        public void InferenceEngine_Run_ReturnsCorrectProbabilities_WhenTheOutputBufferIsOversized()
        {
            // The end-to-end path that made this a product defect rather than a helper-function trap.
            // InferenceEngine accepts the oversized span, Sequential forwards it unsliced, and
            // SoftmaxActivation.ForwardInference hands it to StableSoftmax.
            OverfitLicense.SuppressNotice = true;

            const int inputSize = 16;

            var input = new float[inputSize];

            for (var i = 0; i < inputSize; i++)
            {
                input[i] = (i % 5) * 0.25f - 0.5f;
            }

            using var model = new Sequential(
                new LinearLayer(inputSize, Classes),
                new SoftmaxActivation());

            using var engine = InferenceEngine.FromSequential(
                model,
                inputSize,
                Classes,
                new InferenceEngineOptions
                {
                    WarmupIterations = 0,
                    MaxIntermediateElements = 4 * 1024
                });

            var oversized = new float[OversizedBuffer];

            engine.Run(input, oversized);

            var sum = 0.0;

            for (var i = 0; i < Classes; i++)
            {
                sum += oversized[i];
            }

            Assert.Equal(1.0, sum, 5);
        }

        /// <summary>
        /// A deliberately plain reference, in double precision, with no shared code path. It is not a
        /// numerically clever softmax — these logits are small, so it does not need to be, and an oracle
        /// that shares the subject's technique cannot refute it.
        /// </summary>
        private static double[] ReferenceSoftmax(ReadOnlySpan<float> logits)
        {
            var max = double.NegativeInfinity;

            for (var i = 0; i < logits.Length; i++)
            {
                if (logits[i] > max)
                {
                    max = logits[i];
                }
            }

            var exps = new double[logits.Length];
            var total = 0.0;

            for (var i = 0; i < logits.Length; i++)
            {
                exps[i] = Math.Exp(logits[i] - max);
                total += exps[i];
            }

            for (var i = 0; i < logits.Length; i++)
            {
                exps[i] /= total;
            }

            return exps;
        }
    }
}
