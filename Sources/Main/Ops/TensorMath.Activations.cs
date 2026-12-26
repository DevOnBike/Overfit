// Copyright (c) 2026 DevOnBike.
// This file is part of DevonBike Overfit.
// DevonBike Overfit is licensed under the GNU AGPLv3.
// For commercial licensing options, contact: devonbike@gmail.com

using System.Numerics;
using System.Numerics.Tensors;
using DevOnBike.Overfit.Autograd;

namespace DevOnBike.Overfit.Ops
{
    public static partial class TensorMath
    {
        // ====================================================================
        // RELU
        // ====================================================================

        /// <summary>Compatibility shim — delegates to <see cref="ComputationGraph.Relu"/> (PR5-7b).</summary>
        public static AutogradNode ReLU(ComputationGraph? graph, AutogradNode input)
            => graph != null
                ? graph.Relu(input)
                : ComputationGraph.ReluOp(null, input);

        public static void ReluBackward(AutogradNode input, AutogradNode output)
        {
            if (!input.RequiresGrad)
            {
                return;
            }

            var inS = input.DataView.AsReadOnlySpan();
            var goS = output.GradView.AsReadOnlySpan();
            var giS = input.GradView.AsSpan();

            var i = 0;

            // NOTE (measured 2026-06-11, don't re-attempt): an explicit Vector512 variant of this loop
            // was ≈0 (444→431 ms aggregate, noise) — the op is 3-stream memory-bound (in + gradOut +
            // gradIn r/w), so SIMD width past 256-bit buys nothing. Same verdict as ReLU forward.
            if (Vector.IsHardwareAccelerated)
            {
                var vCount = Vector<float>.Count;
                var vZero = Vector<float>.Zero;

                for (; i <= inS.Length - vCount; i += vCount)
                {
                    var vIn = new Vector<float>(inS.Slice(i));
                    var vMask = Vector.GreaterThan(vIn, vZero);
                    var vGradToPass = Vector.ConditionalSelect(vMask, new Vector<float>(goS.Slice(i)), vZero);
                    (new Vector<float>(giS.Slice(i)) + vGradToPass).CopyTo(giS.Slice(i));
                }
            }

            for (; i < inS.Length; i++)
            {
                if (inS[i] > 0f)
                {
                    giS[i] += goS[i];
                }
            }
        }

        // ====================================================================
        // SIGMOID
        // ====================================================================

        public static AutogradNode Sigmoid(ComputationGraph? graph, AutogradNode input)
        {
            var output = AllocateNode(graph, input.Shape, input.RequiresGrad, clearMemory: false);
            TensorPrimitives.Sigmoid(input.DataView.AsReadOnlySpan(), output.DataView.AsSpan());

            if (output.RequiresGrad)
            {
                graph?.Record(OpCode.Sigmoid, output, input);
            }
            return output;
        }

        public static void SigmoidBackward(AutogradNode input, AutogradNode output)
        {
            if (!input.RequiresGrad)
            {
                return;
            }

            var outS = output.DataView.AsReadOnlySpan();
            var ogS = output.GradView.AsReadOnlySpan();
            var igS = input.GradView.AsSpan();

#pragma warning disable OVERFIT025 // 4 KB activation tile. Eight times the OVERFIT025 budget, kept deliberately: GeluTile / SiLUTile / StackAllocThreshold are cache-blocking constants on a measured hot path, so shrinking them or moving them to the pool is a PERFORMANCE change and needs an A/B, not a cleanup pass. Signed here rather than hidden in a directory budget so new code in Ops/ is still checked.
            Span<float> buffer = stackalloc float[StackAllocThreshold];
#pragma warning restore OVERFIT025

            for (var i = 0; i < igS.Length; i += StackAllocThreshold)
            {
                var c = Math.Min(StackAllocThreshold, igS.Length - i);
                var b = buffer.Slice(0, c);
                var o = outS.Slice(i, c);

                TensorPrimitives.Subtract(1f, o, b);
                TensorPrimitives.Multiply(o, b, b);
                TensorPrimitives.MultiplyAdd(ogS.Slice(i, c), b, igS.Slice(i, c), igS.Slice(i, c));
            }
        }

        // ====================================================================
        // SOFTMAX (standalone — the fused SoftmaxCrossEntropy is separate)
        // ====================================================================

        /// <summary>
        /// Backward for a row-wise softmax: <c>dx_i = y_i · (dy_i − Σ_j dy_j·y_j)</c> per row.
        ///
        /// <para>Only the OUTPUT is needed, never the input, because the Jacobian of a softmax is
        /// expressed entirely in its own output. The per-row dot product is the term that makes this
        /// not an elementwise operation, and it is why the rows cannot be flattened into one span.</para>
        ///
        /// <para>The gradient ACCUMULATES, matching every other backward here — a node used twice
        /// receives both contributions, and an assignment would silently drop the first.</para>
        /// </summary>
        public static void SoftmaxBackward(AutogradNode input, AutogradNode output)
        {
            if (!input.RequiresGrad)
            {
                return;
            }

            var rows = output.Shape.D0;
            var cols = output.Shape.D1;

            var outS = output.DataView.AsReadOnlySpan();
            var ogS = output.GradView.AsReadOnlySpan();
            var igS = input.GradView.AsSpan();

            for (var r = 0; r < rows; r++)
            {
                var offset = r * cols;
                var y = outS.Slice(offset, cols);
                var dy = ogS.Slice(offset, cols);
                var dx = igS.Slice(offset, cols);

                var dot = TensorPrimitives.Dot(dy, y);

                for (var i = 0; i < cols; i++)
                {
                    dx[i] += y[i] * (dy[i] - dot);
                }
            }
        }

        // ====================================================================
        // TANH
        // ====================================================================

        public static AutogradNode Tanh(ComputationGraph? graph, AutogradNode input)
        {
            var output = AllocateNode(graph, input.Shape, input.RequiresGrad, clearMemory: false);
            TensorPrimitives.Tanh(input.DataView.AsReadOnlySpan(), output.DataView.AsSpan());

            if (output.RequiresGrad)
            {
                graph?.Record(OpCode.Tanh, output, input);
            }
            return output;
        }

        public static void TanhBackward(AutogradNode input, AutogradNode output)
        {
            if (!input.RequiresGrad)
            {
                return;
            }

            var outS = output.DataView.AsReadOnlySpan();
            var ogS = output.GradView.AsReadOnlySpan();
            var igS = input.GradView.AsSpan();

#pragma warning disable OVERFIT025 // 4 KB activation tile. Eight times the OVERFIT025 budget, kept deliberately: GeluTile / SiLUTile / StackAllocThreshold are cache-blocking constants on a measured hot path, so shrinking them or moving them to the pool is a PERFORMANCE change and needs an A/B, not a cleanup pass. Signed here rather than hidden in a directory budget so new code in Ops/ is still checked.
            Span<float> buffer = stackalloc float[StackAllocThreshold];
#pragma warning restore OVERFIT025

            for (var i = 0; i < igS.Length; i += StackAllocThreshold)
            {
                var c = Math.Min(StackAllocThreshold, igS.Length - i);
                var b = buffer.Slice(0, c);
                var o = outS.Slice(i, c);

                TensorPrimitives.Multiply(o, o, b);
                TensorPrimitives.Subtract(1f, b, b);
                TensorPrimitives.MultiplyAdd(ogS.Slice(i, c), b, igS.Slice(i, c), igS.Slice(i, c));
            }
        }

        // ====================================================================
        // DROPOUT
        // ====================================================================

        public static AutogradNode Dropout(ComputationGraph? graph, AutogradNode input, float probability, bool isTraining)
        {
            var output = AllocateNode(graph, input.Shape, input.RequiresGrad, clearMemory: false);

            if (!isTraining || probability <= 0f)
            {
                input.DataView.AsReadOnlySpan().CopyTo(output.DataView.AsSpan());
                return output;
            }

            // Mask becomes a fully-fledged node with its own memory on the tape
            var mask = AllocateNode(graph, input.Shape, false, clearMemory: false);
            var scale = 1f / (1f - probability);

            var inS = input.DataView.AsReadOnlySpan();
            var outS = output.DataView.AsSpan();
            var maskS = mask.DataView.AsSpan();

            for (var i = 0; i < inS.Length; i++)
            {
                var keep = Random.Shared.NextSingle() >= probability;
                maskS[i] = keep ? scale : 0f;
                outS[i] = inS[i] * maskS[i];
            }

            if (output.RequiresGrad)
            {
                graph?.Record(OpCode.Dropout, output, input, mask); // Mask jako node context B
            }

            if (!(output.RequiresGrad))
            {
                mask.Dispose();
            }

            return output;
        }

        public static void DropoutBackward(AutogradNode input, AutogradNode mask, AutogradNode output)
        {
            TensorPrimitives.MultiplyAdd(output.GradView.AsReadOnlySpan(), mask.DataView.AsReadOnlySpan(), input.GradView.AsSpan(), input.GradView.AsSpan());
        }

        /// <summary>
        /// Spatial dropout for conv feature maps <c>[N, C, H, W]</c> — drops <b>whole channels</b> (each
        /// channel's H·W block is kept or zeroed together, inverted-scaled by <c>1/(1−p)</c>), the right
        /// regulariser when neighbouring pixels are strongly correlated. Identity at inference. Reuses the
        /// elementwise <see cref="DropoutBackward"/> (the mask is channel-constant but the backward
        /// <c>dx = dy⊙mask</c> is mask-shape-agnostic).
        /// </summary>
        public static AutogradNode Dropout2D(ComputationGraph? graph, AutogradNode input, float probability, bool isTraining)
        {
            var output = AllocateNode(graph, input.Shape, input.RequiresGrad, clearMemory: false);

            if (!isTraining || probability <= 0f)
            {
                input.DataView.AsReadOnlySpan().CopyTo(output.DataView.AsSpan());
                return output;
            }

            int n = input.Shape.D0, c = input.Shape.D1;
            var hw = input.Shape.D2 * input.Shape.D3;
            var mask = AllocateNode(graph, input.Shape, false, clearMemory: false);
            var scale = 1f / (1f - probability);

            var inS = input.DataView.AsReadOnlySpan();
            var outS = output.DataView.AsSpan();
            var maskS = mask.DataView.AsSpan();

            for (var ni = 0; ni < n; ni++)
            {
                for (var ci = 0; ci < c; ci++)
                {
                    var m = Random.Shared.NextSingle() >= probability ? scale : 0f;
                    var off = (ni * c + ci) * hw;
                    for (var i = 0; i < hw; i++)
                    {
                        maskS[off + i] = m;
                        outS[off + i] = inS[off + i] * m;
                    }
                }
            }

            if (output.RequiresGrad)
            {
                graph?.Record(OpCode.Dropout, output, input, mask);   // reuse elementwise dropout backward
            }

            if (!(output.RequiresGrad))
            {
                mask.Dispose();
            }

            return output;
        }
    }
}