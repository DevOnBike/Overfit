// Copyright (c) 2026 DevOnBike.
// This file is part of DevonBike Overfit.
// DevonBike Overfit is licensed under the GNU AGPLv3.
// For commercial licensing options, contact: devonbike@gmail.com

using System.Diagnostics;
using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using DevOnBike.Overfit.Diagnostics;
using DevOnBike.Overfit.Ops;
using DevOnBike.Overfit.Runtime;
using DevOnBike.Overfit.Tensors.Core;

namespace DevOnBike.Overfit.Autograd
{
    /// <summary>
    /// Manages the recording and execution of operations for automatic differentiation (Reverse Mode).
    /// </summary>
    public sealed partial class ComputationGraph : IDisposable
    {
        private const int InitialCapacity = 4096;

        // Default remains the original large arena for local/runtime behavior.
        // GitHub Actions gets a smaller default to avoid unmanaged OOM in tests that create
        // many short-lived ComputationGraph instances without disposing them immediately.
        private const int DefaultTapeBufferElements = 50_000_000;
        private const int CiTapeBufferElements = 1_048_576;
        private const string TapeBufferElementsEnvironmentVariable = OverfitEnvironment.GraphTapeBufferElements;

        private static readonly int OpCodeCount = Enum.GetValues<OpCode>().Length;

        private int _opCount;
        private TapeOp[] _tape = new TapeOp[InitialCapacity];

        // Segment delegates for OpCode.Checkpoint ops; the tape op stores the list index in I1
        // (keeps TapeOp free of a delegate field). Cleared by Reset().
        private List<CheckpointSegment>? _checkpointSegments;
        private Conv2DWorkspace? _conv2DWorkspace;

        // Huge arena buffer: bypasses GC and ArrayPool for intermediate tensor storage.
        public readonly NativeBufferManaged<float> TapeBuffer;

        public ComputationGraph()
            : this(ResolveDefaultTapeBufferElements())
        {
        }

        public ComputationGraph(int tapeBufferElements)
        {
            if (tapeBufferElements <= 0)
            {
                throw new ArgumentOutOfRangeException(
                    nameof(tapeBufferElements),
                    "Tape buffer size must be greater than zero.");
            }

            TapeBuffer = new NativeBufferManaged<float>(tapeBufferElements, clearMemory: false);
        }

        public bool IsRecording { get; set; } = true;

        public int RecordedOpCount => _opCount;

        /// <summary>
        /// Fast allocation of raw storage from the arena.
        /// Returns only storage, without shape metadata.
        /// </summary>
        public TensorStorage<float> AllocateIntermediate(int length)
        {
            return new TensorStorage<float>(TapeBuffer, length);
        }

        internal Conv2DWorkspace GetConv2DWorkspace(
            int batchSize,
            int inC,
            int outC,
            int h,
            int w,
            int k,
            int padding = 0,
            int stride = 1)
        {
            var outH = (h + 2 * padding - k) / stride + 1;
            var outW = (w + 2 * padding - k) / stride + 1;
            var kSqInC = k * k * inC;
            var spatialOut = outH * outW;
            var colLength = kSqInC * spatialOut;
            var partialWeightGradientLength = outC * kSqInC;
            var workerCount = Math.Max(1, Math.Min(Environment.ProcessorCount, Math.Max(1, batchSize)));

            _conv2DWorkspace ??= new Conv2DWorkspace();

            _conv2DWorkspace.Ensure(
                workerCount,
                colLength,
                partialWeightGradientLength);

            return _conv2DWorkspace;
        }

        public void Record(
            OpCode code,
            AutogradNode output,
            AutogradNode? a,   // null for ops whose inputs live in NodeContext (e.g. StackTimesteps)
            AutogradNode? b = null,
            int i0 = 0,
            int i1 = 0,
            int i2 = 0,
            int i3 = 0,
            int i4 = 0,
            AutogradNode? c0 = null,
            AutogradNode? c1 = null,
            AutogradNode? c2 = null,
            AutogradNode? c3 = null,
            AutogradNode? c4 = null,
            int contextCount = 0,
            AutogradNode[]? nodeContext = null)
        {
            if (!IsRecording)
            {
                return;
            }

            if (_opCount >= _tape.Length)
            {
                Array.Resize(ref _tape, _tape.Length * 2);
            }

            _tape[_opCount++] = new TapeOp(
                code,
                output,
                a,
                b,
                i0,
                i1,
                i2,
                i3,
                i4,
                c0,
                c1,
                c2,
                c3,
                c4,
                contextCount,
                nodeContext);

            OverfitTelemetry.RecordGraphRecordOp(code);
        }

        /// <summary>
        /// Records an Embedding operation. Token ids are stored in TapeOp.IntData
        /// for scatter-add gradient accumulation during backward.
        /// </summary>
        internal void RecordEmbedding(
            OpCode code,
            AutogradNode output,
            AutogradNode embeddings,
            int[] tokenIds)
        {
            if (!IsRecording)
            {
                return;
            }

            if (_opCount >= _tape.Length)
            {
                Array.Resize(ref _tape, _tape.Length * 2);
            }

            _tape[_opCount++] = new TapeOp(
                code,
                output,
                embeddings,
                intData: tokenIds);
        }

        public void Backward(AutogradNode lossNode)
        {
            if (lossNode == null || !lossNode.RequiresGrad)
            {
                return;
            }

            lossNode.GradView.AsSpan().Fill(1f);

            for (var i = _opCount - 1; i >= 0; i--)
            {
                ExecuteBackward(in _tape[i]);
            }
        }

        // ── Per-OpCode backward profiling (toggleable, zero overhead when off) ──
        //
        // When BackwardProfileEnabled = true, ExecuteBackward stamps elapsed
        // ticks per OpCode into _opTicks / _opCount. Drain via
        // GetBackwardOpProfile() and reset with ResetBackwardProfile().
        //
        // Cost when enabled: 2 × Stopwatch.GetTimestamp() per backward op,
        // ~50 ns each — negligible vs any real backward kernel. Cost when
        // disabled: one null check.

        private long[]? _opTicks;
        private int[]? _opCount2;

        public bool BackwardProfileEnabled
        {
            get => _opTicks != null;
            set
            {
                if (value)
                {
                    _opTicks ??= new long[OpCodeCount];
                    _opCount2 ??= new int[OpCodeCount];
                    return;
                }

                _opTicks = null;
                _opCount2 = null;
            }
        }

        public IReadOnlyList<BackwardOpProfile> GetBackwardOpProfile()
        {
            if (_opTicks == null || _opCount2 == null)
            {
                return [];
            }

            var result = new List<BackwardOpProfile>(OpCodeCount);
            for (var i = 0; i < OpCodeCount; i++)
            {
                if (_opCount2[i] > 0)
                {
                    var ms = _opTicks[i] * 1000.0 / Stopwatch.Frequency;
                    result.Add(new BackwardOpProfile((OpCode)i, _opCount2[i], ms, 0));
                }
            }
            return result;
        }

        public void ResetBackwardProfile()
        {
            if (_opTicks == null || _opCount2 == null)
            {
                return;
            }
            Array.Clear(_opTicks);
            Array.Clear(_opCount2);
        }

        /*
        public AutogradNode Add(AutogradNode left, AutogradNode right) => TensorMath.Add(this, left, right);

        public AutogradNode AddBias(AutogradNode input, AutogradNode bias) => TensorMath.AddBias(this, input, bias);

        public AutogradNode MatMul(AutogradNode left, AutogradNode right) => TensorMath.MatMul(this, left, right);

        public AutogradNode ReLU(AutogradNode input) => TensorMath.ReLU(this, input);

        public AutogradNode MeanSquaredError(AutogradNode prediction, AutogradNode target) => TensorMath.MSELoss(this, prediction, target);

        public AutogradNode DirectionalLoss(AutogradNode prediction, AutogradNode target, float gamma = 10f) =>
            TensorMath.DirectionalLoss(this, prediction, target, gamma);

        public AutogradNode Sigmoid(AutogradNode input) => TensorMath.Sigmoid(this, input);

        public AutogradNode Tanh(AutogradNode input) => TensorMath.Tanh(this, input);
*/
        public AutogradNode Multiply(AutogradNode a, AutogradNode b) => TensorMath.Multiply(this, a, b);

        public AutogradNode GateSlice(AutogradNode gates, int hiddenSize, int gateIndex) =>
            TensorMath.GateSlice(this, gates, hiddenSize, gateIndex);

        public AutogradNode AddInPlace(AutogradNode target, AutogradNode source)
        {
            TensorPrimitives.Add(
                target.DataView.AsSpan(),
                source.DataView.AsReadOnlySpan(),
                target.DataView.AsSpan());

            if (IsRecording)
            {
                Record(OpCode.AddInPlace, output: target, a: source);
            }

            return target;
        }

        private void ExecuteBackward(in TapeOp op)
        {
            if (_opTicks == null)
            {
                ExecuteBackwardInner(in op);
                return;
            }

            var start = Stopwatch.GetTimestamp();
            ExecuteBackwardInner(in op);
            _opTicks[(int)op.Code] += Stopwatch.GetTimestamp() - start;
            _opCount2![(int)op.Code]++;
        }

        // INVARIANT: the opcode determines which operands are populated — Record() fills exactly the fields
        // its OpCode needs, and each case below reads only those. The `!` assertions encode that pairing;
        // a null here would mean Record and this switch disagree about an opcode, which is a bug in the
        // tape, not a runtime condition to check for.
        private void ExecuteBackwardInner(in TapeOp op)
        {
            switch (op.Code)
            {
                case OpCode.Add:
                    TensorMath.AddBackward(op.A!, op.B!, op.Output);
                    break;

                case OpCode.Subtract:
                    TensorMath.SubtractBackward(op.A!, op.B!, op.Output);
                    break;

                case OpCode.AddBias:
                    TensorMath.AddBiasBackward(op.A!, op.B!, op.Output);
                    break;

                case OpCode.MatMul:
                    TensorMath.MatMulBackward(op.A!, op.B!, op.Output);
                    break;

                case OpCode.Linear:
                    TensorMath.LinearBackward(op.A!, op.B!, op.C0!, op.Output);
                    break;

                case OpCode.ReLU:
                    TensorMath.ReluBackward(op.A!, op.Output);
                    break;

                case OpCode.Dropout:
                    TensorMath.DropoutBackward(op.A!, op.B!, op.Output);
                    break;

                case OpCode.MseLoss:
                    TensorMath.MSELossBackward(op.A!, op.B!, op.Output);
                    break;

                case OpCode.SoftmaxCrossEntropy:
                    TensorMath.SoftmaxCrossEntropyBackward(op.A!, op.B!, op.Output, op.C0!);
                    break;

                case OpCode.Conv2D:
                    TensorMath.UnpackConvParams(op.I4, out var convK, out var convPad, out var convStride);
                    TensorMath.Conv2DBackward(this, op.A!, op.B!, op.Output, op.C0!, op.I0, op.I1, op.I2, op.I3, convK, convPad, convStride);
                    break;

                case OpCode.DepthwiseConv2D:
                    TensorMath.UnpackConvParams(op.I0, out var dwK, out var dwPad, out var dwStride);
                    TensorMath.DepthwiseConv2DBackward(
                        this, op.A!, op.B!, op.Output, op.C0!,
                        op.A!.Shape.D1, op.A!.Shape.D2, op.A!.Shape.D3, dwK, dwPad, dwStride);
                    break;

                case OpCode.MaxPool2D:
                    TensorMath.MaxPool2DBackward(op.A!, op.B!, op.Output);
                    break;

                case OpCode.GlobalAveragePool2D:
                    TensorMath.GlobalAvgPool2DBackward(op.A!, op.Output, op.I0, op.I1, op.I2);
                    break;

                case OpCode.BatchNorm2D:
                    TensorMath.BatchNorm2DBackward(op.A!, op.Output, op.C0!, op.C1!, op.C2!, op.C3!);
                    break;

                case OpCode.BatchNorm1D:
                    TensorMath.BatchNorm1DBackward(op.A!, op.Output, op.C0!, op.C1!, op.C2!, op.C3!);
                    break;

                case OpCode.LayerNorm:
                    TensorMath.LayerNormBackward(op.A!, op.Output, op.C0!, op.C1!, op.C2!, op.C3!);
                    break;

                case OpCode.Embedding:
                    TensorMath.EmbeddingBackward(op.A!, op.Output, op.IntData!);
                    break;

                case OpCode.ScaledDotProductAttention:
                    TensorMath.ScaledDotProductAttentionBackward(
                        op.A!,        // q
                        op.B!,        // k
                        op.C0!,       // v
                        op.C1!,       // attnWeights (GraphAuxiliary)
                        op.Output,
                        op.I0,       // seqLen
                        op.I1,       // dk
                        op.I2 == 1); // causalMask
                    break;

                case OpCode.Gelu:
                    TensorMath.GeluBackward(op.A!, op.Output);
                    break;

                case OpCode.SiLU:
                    TensorMath.SiLUBackward(op.A!, op.Output);
                    break;

                case OpCode.RmsNorm:
                    TensorMath.RmsNormBackward(op.A!, op.Output, op.C0!, op.C1!);
                    break;

                case OpCode.Rope:
                    TensorMath.RopeBackward(op.A!, op.Output, op.C0!, op.C1!, op.I0 == 1);
                    break;

                case OpCode.ExpandKvHeads:
                    TensorMath.ExpandKvHeadsBackward(op.A!, op.Output, op.I0, op.I1);
                    break;

                case OpCode.Transpose01:
                    TensorMath.Transpose01Backward(op.A!, op.Output);
                    break;

                case OpCode.Reshape:
                    TensorMath.ReshapeBackward(op.A!, op.Output);
                    break;

                case OpCode.TransposeLastTwo:
                    TensorMath.TransposeLastTwoBackward(op.A!, op.Output);
                    break;

                case OpCode.Sigmoid:
                    TensorMath.SigmoidBackward(op.A!, op.Output);
                    break;

                case OpCode.Softmax:
                    TensorMath.SoftmaxBackward(op.A!, op.Output);
                    break;

                case OpCode.Tanh:
                    TensorMath.TanhBackward(op.A!, op.Output);
                    break;

                case OpCode.Multiply:
                    TensorMath.MultiplyBackward(op.A!, op.B!, op.Output);
                    break;

                case OpCode.GateSlice:
                    TensorMath.GateSliceBackward(op.A!, op.Output, op.I1, op.I0);
                    break;

                case OpCode.TimestepSlice:
                    TensorMath.TimestepSliceBackward(op.A!, op.Output, op.I0, op.I1, op.I2);
                    break;

                case OpCode.StackTimesteps:
                    TensorMath.StackTimestepsBackward(op.NodeContext!, op.Output, op.I0, op.I1, op.I2);
                    break;

                case OpCode.RepeatVector:
                    TensorMath.RepeatVectorBackward(op.A!, op.Output, op.I0, op.I1);
                    break;

                case OpCode.FusedLSTMStep:
                    TensorMath.FusedLSTMStepBackward(op.A!, op.B!, op.Output, op.NodeContext!);
                    break;

                case OpCode.DirectionalLoss:
                    TensorMath.DirectionalLossBackward(op.A!, op.B!, op.Output, BitConverter.Int32BitsToSingle(op.I0));
                    break;

                case OpCode.AddInPlace:
                    if (op.A!.RequiresGrad)
                    {
                        TensorPrimitives.Add(
                            op.A!.GradView.AsSpan(),
                            op.Output.GradView.AsReadOnlySpan(),
                            op.A!.GradView.AsSpan());
                    }

                    break;

                case OpCode.Checkpoint:
                    CheckpointBackward(in op);
                    break;

                case OpCode.FrozenQuantizedLinear:
                    FrozenQuantizedLinearBackward(in op);
                    break;
            }
        }

        public void Reset()
        {
            for (var i = 0; i < _opCount; i++)
            {
                ref readonly var op = ref _tape[i];

                // Dispose by ownership — no hardcoded OpCode switch needed.
                //
                // op.Output  → GraphTemporary  (activation output of this op)
                // op.B!, C0-C4 → GraphAuxiliary (e.g., maxIndices, probsNode, mean/invStd)
                //               or Parameter   (gamma/beta nodes) → do NOT dispose
                //               or null
                // op.A!       → output of previous TapeOp, disposed by its own entry → skip
                //
                // By routing all allocation through graph factory methods (Etap 3),
                // every node has Ownership set correctly at birth. Reset() trusts it.
                DisposeIfGraphOwned(op.Output);
                DisposeIfGraphOwned(op.B!);
                DisposeIfGraphOwned(op.C0!);
                DisposeIfGraphOwned(op.C1!);
                DisposeIfGraphOwned(op.C2!);
                DisposeIfGraphOwned(op.C3!);
                DisposeIfGraphOwned(op.C4!);

                if (op.NodeContext! != null)
                {
                    foreach (var node in op.NodeContext!)
                    {
                        DisposeIfGraphOwned(node);
                    }
                }
            }

            if (_opCount > 0)
            {
                Array.Clear(_tape, 0, _opCount);
            }

            _opCount = 0;
            _checkpointSegments?.Clear();
            _frozenQuantWeights?.Clear();

            // Reset arena without involving GC.
            TapeBuffer.ResetOffset();
        }

        [MethodImpl(
            MethodImplOptions.AggressiveInlining)]
        private static void DisposeIfGraphOwned(AutogradNode? node)
        {
            if (node is
                {
                    Ownership: AutogradNodeOwnership.GraphTemporary
                                  or AutogradNodeOwnership.GraphAuxiliary
                })
            {
                node.Dispose();
            }
        }



        public void Dispose()
        {
            _conv2DWorkspace?.Dispose();
            TapeBuffer.Dispose();
        }

        private static int ResolveDefaultTapeBufferElements()
        {
            var explicitValue = Environment.GetEnvironmentVariable(TapeBufferElementsEnvironmentVariable);

            if (int.TryParse(explicitValue, out var parsed) && parsed > 0)
            {
                return parsed;
            }

            var isGitHubActions = string.Equals(
                Environment.GetEnvironmentVariable(OverfitEnvironment.GitHubActions),
                "true",
                StringComparison.OrdinalIgnoreCase);

            return isGitHubActions
                ? CiTapeBufferElements
                : DefaultTapeBufferElements;
        }

        /// <summary>
        /// Backward pass using gradient already seeded in <paramref name="node"/>.GradView.
        /// Does NOT overwrite the gradient with 1.0 — use when caller computes a custom
        /// loss gradient and seeds the output node manually before calling this.
        /// </summary>
        public void BackwardFromGrad(AutogradNode node)
        {
            for (var i = _opCount - 1; i >= 0; i--)
            {
                ref readonly var op = ref _tape[i];
                ExecuteBackward(in op);
            }
        }

        /// <summary>
        /// Gradient checkpointing: runs <paramref name="segment"/> but does NOT keep its internal
        /// activations on this graph — only the input and output. In the backward pass the segment is
        /// re-run (recomputed) to regenerate the activations just-in-time, then backpropagated. Trades a
        /// second forward of the segment for a lower live-activation peak — the lever to train deeper /
        /// bigger models in the same arena. The segment must be deterministic and depend only on
        /// <paramref name="input"/> + captured parameters (their grads accumulate during the recompute).
        /// <paramref name="subArenaElements"/> sizes the throwaway recompute arena (must fit the segment).
        /// </summary>
        public AutogradNode Checkpoint(CheckpointSegment segment, AutogradNode input, int subArenaElements = 1 << 20)
        {
            ArgumentNullException.ThrowIfNull(segment);
            ArgumentNullException.ThrowIfNull(input);

            // Forward: compute output VALUES in a throwaway sub-graph (no recording, internals freed with
            // it), copy them into a main-arena output node. The main tape keeps only input + output.
            using var fwd = new ComputationGraph(subArenaElements) { IsRecording = false };
            var subOut = segment(fwd, input);
            var output = CreateTemporary(subOut.Shape, input.RequiresGrad, clearMemory: false);
            subOut.DataView.AsReadOnlySpan().CopyTo(output.DataView.AsSpan());

            if (IsRecording && input.RequiresGrad)
            {
                var idx = (_checkpointSegments ??= []).Count;
                _checkpointSegments.Add(segment);
                Record(OpCode.Checkpoint, output, a: input, i0: subArenaElements, i1: idx);
            }

            return output;
        }

        /// <summary>Backward for <see cref="OpCode.Checkpoint"/> — re-run the segment, seed the output grad, backprop.</summary>
        private void CheckpointBackward(in TapeOp op)
        {
            var segment = _checkpointSegments![op.I1];

            // Re-run the segment forward (recording) on a throwaway sub-graph against the SAME input +
            // parameter nodes, so backprop accumulates dL/dinput and dL/dparams into the shared main nodes.
            using var bwd = new ComputationGraph(op.I0);
            var subOut = segment(bwd, op.A!);   // Checkpoint always records its input as operand A
            op.Output.GradView.AsReadOnlySpan().CopyTo(subOut.GradView.AsSpan());
            bwd.BackwardFromGrad(subOut);
        }
    }
}
