// Copyright (c) 2026 DevOnBike.
// This file is part of DevonBike Overfit.
// DevonBike Overfit is licensed under the GNU AGPLv3.
// For commercial licensing options, contact: devonbike@gmail.com

using System.Numerics.Tensors;
using DevOnBike.Overfit.Autograd;
using DevOnBike.Overfit.DeepLearning.Abstractions;
using DevOnBike.Overfit.Ops;
using DevOnBike.Overfit.Tensors;

namespace DevOnBike.Overfit.DeepLearning
{
    public sealed class ResidualBlock : IModule
    {
        private readonly BatchNorm1D _bn1;
        private readonly BatchNorm1D _bn2;
        private readonly LinearLayer _linear1;
        private readonly LinearLayer _linear2;

        public ResidualBlock(int hiddenSize)
        {
            _linear1 = new LinearLayer(hiddenSize, hiddenSize);
            _bn1 = new BatchNorm1D(hiddenSize);
            _linear2 = new LinearLayer(hiddenSize, hiddenSize);
            _bn2 = new BatchNorm1D(hiddenSize);
        }

        public bool IsTraining { get; private set; } = true;

        public void Train()
        {
            IsTraining = true;
            _linear1.Train();
            _bn1.Train();
            _linear2.Train();
            _bn2.Train();
        }

        public void Eval()
        {
            IsTraining = false;
            _linear1.Eval();
            _bn1.Eval();
            _linear2.Eval();
            _bn2.Eval();
        }

        public void InvalidateParameterCaches()
        {
            _linear1.InvalidateParameterCaches();
            _bn1.InvalidateParameterCaches();
            _linear2.InvalidateParameterCaches();
            _bn2.InvalidateParameterCaches();
        }

        public void ForwardInference(ReadOnlySpan<float> input, Span<float> output)
        {
            var hiddenSize = _linear1.Weights.Shape.D0;

            using var buf1 = new PooledBuffer<float>(hiddenSize);
            using var buf2 = new PooledBuffer<float>(hiddenSize);

            var b1 = buf1.Span;
            var b2 = buf2.Span;

            _linear1.ForwardInference(input, b1);
            _bn1.ForwardInference(b1, b2);
            TensorPrimitives.Max(b2, 0f, b1);
            _linear2.ForwardInference(b1, b2);
            _bn2.ForwardInference(b2, b1);
            // Slice to input.Length. A residual block's output is the same length as its input,
            // and that is all this method may write. The activation below used to run over the WHOLE
            // destination, so an oversized span — which Sequential hands the last module unsliced, and
            // InferenceEngine.Run accepts — had its tail clamped to max(stale, 0). The returned values
            // were always correct; memory past the output was not. FIXED 2026-12-26, third and mildest
            // instance of the root cause behind the StableSoftmax defect of the same day.
            var result = output.Slice(0, input.Length);

            TensorPrimitives.Add(b1, input, result);
            TensorPrimitives.Max(result, 0f, result);
        }

        public AutogradNode Forward(ComputationGraph? graph, AutogradNode input)
        {
            var batch = input.DataView.GetDim(0);
            var cols = input.DataView.Rank > 1 ? input.DataView.GetDim(1) : input.DataView.Size;

            return ForwardCore(graph, input);
        }

        private AutogradNode ForwardCore(ComputationGraph? graph, AutogradNode input)
        {
            if (graph == null || !IsTraining)
            {
                var out1 = _linear1.Forward(null, input);
                using var bn1Out = _bn1.Forward(null, out1);
                using var a1 = TensorMath.ReLU(null, bn1Out);
                var out2 = _linear2.Forward(null, a1);
                using var bn2Out = _bn2.Forward(null, out2);

                // IN-PLACE (INFERENCJA): OszczÃ„â„¢dnoÃ…â€ºÃ„â€¡ pamiÃ„â„¢ci na produkcji!
                // Zamiast: using var added = TensorMath.Add(null, bn2Out, input);
                TensorPrimitives.Add(
                    bn2Out.DataView.AsSpan(),
                    input.DataView.AsReadOnlySpan(),
                    bn2Out.DataView.AsSpan());

                return TensorMath.ReLU(null, bn2Out);
            }

            var tOut1 = _linear1.Forward(graph, input);
            var tBn1 = _bn1.Forward(graph, tOut1);
            var tA1 = ComputationGraph.ReluOp(graph, tBn1);
            var tOut2 = _linear2.Forward(graph, tA1);
            var tBn2 = _bn2.Forward(graph, tOut2);

            // IN-PLACE (TRENING): Zabijamy te 42 MB alokacji na epokÃ„â„¢!
            // Zamiast: var tAdded = TensorMath.Add(graph, tBn2, input);
            var tAdded = ComputationGraph.AddOp(graph, tBn2, input);

            return ComputationGraph.ReluOp(graph, tAdded);
        }

        public IEnumerable<AutogradNode> Parameters()
        {
            foreach (var p in _linear1.Parameters())
            {
                yield return p;
            }
            foreach (var p in _bn1.Parameters())
            {
                yield return p;
            }
            foreach (var p in _linear2.Parameters())
            {
                yield return p;
            }
            foreach (var p in _bn2.Parameters())
            {
                yield return p;
            }
        }

        public void Save(BinaryWriter bw)
        {
            _linear1.Save(bw);
            _bn1.Save(bw);
            _linear2.Save(bw);
            _bn2.Save(bw);
        }

        public void Load(BinaryReader br)
        {
            _linear1.Load(br);
            _bn1.Load(br);
            _linear2.Load(br);
            _bn2.Load(br);
        }

        public void Dispose()
        {
            _linear1.Dispose();
            _bn1.Dispose();
            _linear2.Dispose();
            _bn2.Dispose();
        }

        public void Save(string path)
        {
            using var fs = new FileStream(path, FileMode.Create);
            using var bw = new BinaryWriter(fs);
            Save(bw);
        }

        public void Load(string path)
        {
            if (!File.Exists(path))
            {
                throw new FileNotFoundException($"Model weights file not found: {path}");
            }

            using var fs = new FileStream(path, FileMode.Open);
            using var br = new BinaryReader(fs);
            Load(br);
        }
    }
}