// Copyright (c) 2026 DevOnBike.
// This file is part of DevonBike Overfit.
// DevonBike Overfit is licensed under the GNU AGPLv3.
// For commercial licensing options, contact: devonbike@gmail.com

using DevOnBike.Overfit.DeepLearning;

namespace DevOnBike.Overfit.Tests.DeepLearning.Modules
{
    /// <summary>
    /// <para><c>ResidualBlock.ForwardInference</c> must write exactly <c>input.Length</c> elements of the
    /// destination span. Before 2026-12-26 the final activation ran over the WHOLE destination, so an
    /// oversized span had its tail overwritten with <c>max(stale, 0)</c>.</para>
    ///
    /// <para><b>This is the third instance of one root cause, and the mildest of the three.</b> The cause
    /// is the same as in the <c>StableSoftmax</c> and <c>BoostedTreeModel.Predict</c> defects fixed on the
    /// same day: a destination span used WHOLE after only part of it was written. Here the operation is
    /// <c>TensorPrimitives.Max(output, 0f, output)</c>, an element-wise activation with no reduction, so
    /// the returned values were always correct. Only memory past the block's own output changed. Do not
    /// read this test as evidence that a residual block returned wrong numbers; it did not.</para>
    ///
    /// <para><b>Why it still matters.</b> <c>ResidualBlock</c> is an <c>IModule</c>, so as the last module
    /// of a <c>Sequential</c> it receives the caller's span unsliced, and <c>InferenceEngine.Run</c>
    /// accepts a span that is larger than required. A caller who keeps its own data after the model's
    /// output — a reused scratch buffer, or one output region inside a larger batch arena — had that data
    /// clamped to zero without being told.</para>
    /// </summary>
    public sealed class ResidualBlockOutputSpanTests
    {
        private const int HiddenSize = 8;
        private const int OversizedBuffer = 24;
        private const float TailSentinel = -7.0f;

        /// <summary>A negative sentinel, because the defect applied <c>max(x, 0)</c> — a positive sentinel
        /// would survive the broken code and the test would pass while the defect was present.</summary>
        [Fact]
        public void ForwardInference_LeavesTheTailUntouched_WhenOutputSpanIsOversized()
        {
            using var block = new ResidualBlock(HiddenSize);
            block.Eval();

            var input = new float[HiddenSize];

            for (var i = 0; i < HiddenSize; i++)
            {
                input[i] = (i % 3) * 0.5f - 0.5f;
            }

            var oversized = new float[OversizedBuffer];

            for (var i = HiddenSize; i < OversizedBuffer; i++)
            {
                oversized[i] = TailSentinel;
            }

            block.ForwardInference(input, oversized);

            for (var i = HiddenSize; i < OversizedBuffer; i++)
            {
                Assert.Equal(TailSentinel, oversized[i]);
            }
        }

        [Fact]
        public void ForwardInference_ProducesTheSameOutput_ForAnExactAndAnOversizedSpan()
        {
            // The block's own output must not depend on the size of the buffer it is given. This is the
            // arm that would catch a fix that sliced too short and truncated the real result.
            using var block = new ResidualBlock(HiddenSize);
            block.Eval();

            var input = new float[HiddenSize];

            for (var i = 0; i < HiddenSize; i++)
            {
                input[i] = (i % 3) * 0.5f - 0.5f;
            }

            var exact = new float[HiddenSize];
            var oversized = new float[OversizedBuffer];

            for (var i = HiddenSize; i < OversizedBuffer; i++)
            {
                oversized[i] = TailSentinel;
            }

            block.ForwardInference(input, exact);
            block.ForwardInference(input, oversized);

            for (var i = 0; i < HiddenSize; i++)
            {
                Assert.Equal(exact[i], oversized[i], 6);
            }
        }
    }
}
