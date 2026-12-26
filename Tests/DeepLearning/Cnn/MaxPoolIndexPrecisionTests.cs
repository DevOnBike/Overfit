// Copyright (c) 2026 DevOnBike.
// This file is part of DevonBike Overfit.
// DevonBike Overfit is licensed under the GNU AGPLv3.
// For commercial licensing options, contact: devonbike@gmail.com

using DevOnBike.Overfit.Kernels;

namespace DevOnBike.Overfit.Tests.DeepLearning.Cnn
{
    /// <summary>
    /// Measures the MaxPool argmax index against the TRUTH rather than against another kernel path.
    ///
    /// <para>The winner indices are stored in a <c>Span&lt;float&gt;</c> (PoolingKernels.cs:166, 441, 465,
    /// 530, 643) and read back with a raw <c>(int)</c> cast by the backward scatter
    /// (<c>TensorMath.Pooling.cs:130</c> — <c>iGS[(int)idxS[i]] += oGS[i];</c>). A float represents
    /// integers exactly only up to 2^24 = 16,777,216.</para>
    ///
    /// <para>The indices are GLOBAL across the whole [B, C, H, W] tensor: real callers pass
    /// <c>batchOffset: n * channels * h * w</c> (<c>TensorMath.Pooling.cs:72</c>), and the kernel comment at
    /// PoolingKernels.cs:160 says the same. So the bound is <c>B*C*H*W</c>, which a MaxPool input of
    /// [32, 64, 112, 112] = 25,690,112 elements exceeds.</para>
    ///
    /// <para>FIXED 2026-12-22. The kernels now store the INT32 BIT PATTERN and the backward scatter
    /// reads it with <c>BitConverter.SingleToInt32Bits</c>, which is exact to 2^31 and drops a
    /// conversion instruction on every path. Before the fix these two tests failed with
    /// <c>Expected: 16777219, Actual: 16777220</c> — one element past the true winner. They are the
    /// regression guard for that fix; the old comment claimed the bound held "by construction" while
    /// nothing enforced it.</para>
    ///
    /// <para>WHY THE EXISTING PARITY TEST CANNOT SEE THIS: <c>MaxPoolPool2Avx2ParityTests</c> compares the
    /// AVX2 path against the scalar path. Both store into <c>float[]</c>, so both round identically. Two
    /// arms that share a defect agree with each other.</para>
    /// </summary>
    public sealed class MaxPoolIndexPrecisionTests
    {
        // One 2x2 window, one channel, pool=2 -> exactly one output.
        // Row-major [1,2 / 3,4]: vertical Max gives col0=3, col1=4; horizontal Max gives 4, from col1.
        // The winner is the bottom-right element, flat index 3, with no tie.
        private const int Channels = 1;
        private const int InputH = 2;
        private const int InputW = 2;
        private const int OutH = 1;
        private const int OutW = 1;
        private const int WinnerFlatIndex = 3;

        private static readonly float[] Window = [1f, 2f, 3f, 4f];

        /// <summary>
        /// 2^24 exactly. A batch item at this offset sits inside a tensor the training path can build:
        /// [32, 64, 112, 112] carries 25,690,112 elements, and batchOffset runs to (B-1)*C*H*W.
        /// </summary>
        private const int BatchOffsetAtFloatLimit = 16_777_216;

        [Fact]
        public void ScalarPool2_RecordsTheExactWinnerIndex_AboveTheFloatLimit()
        {
            var output = new float[Channels * OutH * OutW];
            var indices = new float[Channels * OutH * OutW];

            PoolingKernels.MaxPool2DForwardWithIndicesPool2Scalar(
                Window, output, indices, Channels, InputH, InputW, OutH, OutW, BatchOffsetAtFloatLimit);

            var expected = BatchOffsetAtFloatLimit + WinnerFlatIndex;
            var recorded = BitConverter.SingleToInt32Bits(indices[0]);

            // The VALUE is correct. Only the index is lost, which is why nothing throws in production.
            Assert.Equal(4f, output[0]);

            Assert.Equal(expected, recorded);
        }

        [Fact]
        public void GenericKernel_RecordsTheExactWinnerIndex_AboveTheFloatLimit()
        {
            var output = new float[Channels * OutH * OutW];
            var indices = new float[Channels * OutH * OutW];

            PoolingKernels.MaxPool2DForwardWithIndicesGeneric(
                Window, output, indices, Channels, InputH, InputW, pool: 2, OutH, OutW,
                BatchOffsetAtFloatLimit);

            var expected = BatchOffsetAtFloatLimit + WinnerFlatIndex;
            var recorded = BitConverter.SingleToInt32Bits(indices[0]);

            Assert.Equal(4f, output[0]);

            Assert.Equal(expected, recorded);
        }

        /// <summary>
        /// Control arm. Below the float limit the same kernel records the index exactly, so a failure in the
        /// two tests above is the precision boundary and not a tie-rule or an off-by-one in this fixture.
        /// </summary>
        [Fact]
        public void ScalarPool2_RecordsTheExactWinnerIndex_BelowTheFloatLimit()
        {
            const int SmallOffset = 6272;   // the offset the existing parity test uses

            var output = new float[Channels * OutH * OutW];
            var indices = new float[Channels * OutH * OutW];

            PoolingKernels.MaxPool2DForwardWithIndicesPool2Scalar(
                Window, output, indices, Channels, InputH, InputW, OutH, OutW, SmallOffset);

            Assert.Equal(4f, output[0]);
            Assert.Equal(SmallOffset + WinnerFlatIndex, BitConverter.SingleToInt32Bits(indices[0]));
        }
    }
}
