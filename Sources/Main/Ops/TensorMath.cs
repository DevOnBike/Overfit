// Copyright (c) 2026 DevOnBike.
// This file is part of DevonBike Overfit.
// DevonBike Overfit is licensed under the GNU AGPLv3.
// For commercial licensing options, contact: devonbike@gmail.com

using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using DevOnBike.Overfit.Autograd;
using DevOnBike.Overfit.Tensors;
using DevOnBike.Overfit.Tensors.Core;

// Wpinamy Core

namespace DevOnBike.Overfit.Ops
{
    public static partial class TensorMath
    {
        // ====================================================================
        // CONSTANTS
        // ====================================================================

        private const long ParallelThreshold = 4096;
        private const int StackAllocThreshold = 1024;

        // Was 128. Lowered to 32 after MNIST profiling showed MaxPool2D
        // dominating epoch time (42 %) for B=64 because 64 < 128 → fell into
        // sequential branch. With Parallel.For across batch at B=64 on 32-core
        // Ryzen, per-batch work (~22k ops for MaxPool with 8c×26×26 spatial)
        // amortizes the ~5 µs Parallel.For overhead. Below 32 still sequential
        // — overhead would dominate small-batch cases.
        private const int BatchSequentialThreshold = 32;

        // ====================================================================
        // SOFTMAX
        // ====================================================================

        /// <summary>
        /// Numerically stable softmax over <paramref name="input"/>, written to the first
        /// <c>input.Length</c> elements of <paramref name="output"/>. Anything past that is left alone.
        /// </summary>
        /// <remarks>
        /// <para><b>The slice on the first line is the whole point. FIXED 2026-12-26; it read
        /// <c>var shifted = output;</c> before.</b> <c>TensorPrimitives</c> requires only that a
        /// destination is large ENOUGH, so <c>Subtract</c> wrote <c>input.Length</c> elements while the
        /// following <c>Exp</c> and <c>Sum</c> ran over the WHOLE destination. Every element past the
        /// input length therefore entered the denominator, and nothing threw.</para>
        ///
        /// <para><b>Measured, not reasoned.</b> Ten logits into a freshly allocated 64-element buffer
        /// returned probabilities summing to <b>0.0349</b> instead of 1, because the 54 trailing zeros
        /// each became <c>exp(0) == 1</c>. A reused buffer is worse: a tail of 9.0 drove one probability
        /// from 0.18862 to <b>8.4e-07</b>. The output still looked like a probability vector — every
        /// element positive and small — which is why this survived in a public method with no test.</para>
        ///
        /// <para><b>It reached the product through one call site only.</b>
        /// <c>SoftmaxActivation.ForwardInference</c> passes the caller's span straight through;
        /// <c>Sequential</c> hands the last module that span unsliced; and <c>InferenceEngine.Run</c>
        /// rejects an output span that is too SMALL and accepts one that is too large. The other two
        /// callers were always safe — <c>SoftmaxActivation.Forward</c> slices per batch row, and
        /// <c>TensorMath.Attention</c> passes one span as both source and destination.</para>
        ///
        /// <para>Guarded by <c>StableSoftmaxOutputSpanTests</c>, which carries a control arm at the exact
        /// length so a failure there cannot be mistaken for a broken fixture.</para>
        /// </remarks>
        public static void StableSoftmax(ReadOnlySpan<float> input, Span<float> output)
        {
            var maxVal = TensorPrimitives.Max(input);
            var shifted = output.Slice(0, input.Length);

            TensorPrimitives.Subtract(input, maxVal, shifted);
            TensorPrimitives.Exp(shifted, shifted);

            var sumExp = TensorPrimitives.Sum(shifted);
            TensorPrimitives.Divide(shifted, sumExp, shifted);
        }

        // ====================================================================
        // ZERO-ALLOC NODE FACTORY (DOD)
        // ====================================================================

        /// <summary>
        /// Centralna metoda tworzÄ…ca nowe wÄ™zÅ‚y na taÅ›mie.
        /// Wycina pamiÄ™Ä‡ z Areny (jeÅ›li podano Graf) i opakowuje w lekki AutogradNode.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static AutogradNode AllocateNode(ComputationGraph? graph, TensorShape shape, bool requiresGrad, bool clearMemory = true)
        {
            if (graph != null)
            {
                // Route through graph factory so Ownership is set from birth.
                return requiresGrad
                    ? graph.CreateTemporary(shape, requiresGrad: true, clearMemory: clearMemory)
                    : graph.CreateAuxiliary(shape, clearMemory: clearMemory);
            }

            // No graph (inference path): standalone allocation, not graph-owned.
            var storage = new TensorStorage<float>(shape.Size, clearMemory);
            return new AutogradNode(storage, shape, requiresGrad)
            {
                Ownership = AutogradNodeOwnership.ExternalBorrowed,
            };
        }
    }
}