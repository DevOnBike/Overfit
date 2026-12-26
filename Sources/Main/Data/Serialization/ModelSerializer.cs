// Copyright (c) 2026 DevOnBike.
// This file is part of DevonBike Overfit.
// DevonBike Overfit is licensed under the GNU AGPLv3.
// For commercial licensing options, contact: devonbike@gmail.com

using DevOnBike.Overfit.DeepLearning;
using DevOnBike.Overfit.Tensors.Core;

// Wpinamy Core!

namespace DevOnBike.Overfit.Data.Serialization
{
    public static class ModelSerializer
    {
        public static void SaveModel(string path, ConvLayer conv, LinearLayer fc)
        {
            using var fs = new FileStream(path, FileMode.Create);
            using var bw = new BinaryWriter(fs);

            SaveTensor(bw, conv.Kernels.DataView);

            // conv.Bias added 2026-12-26. It was absent from BOTH SaveModel and LoadModel, so a
            // trained convolution bias was dropped on save and the loaded model silently used
            // whatever the fresh layer was initialised with -- zero. The round trip reported
            // success and returned a different model.
            //
            // No presence flag: ConvLayer.Bias is nullable and useBias defaults to false, so the
            // caller already decides whether the layer has one, and it passes the same layer shape
            // to LoadModel. A file written with useBias: false is therefore byte-identical to
            // before. The only files whose layout changes are the useBias: true ones, and those
            // were already being written without the bias they needed.
            if (conv.Bias != null)
            {
                SaveTensor(bw, conv.Bias.DataView);
            }

            SaveTensor(bw, fc.Weights.DataView);
            SaveTensor(bw, fc.Bias.DataView); // Zmieniono Biases na Bias (zgodnie z LinearLayer)
        }

        public static void LoadModel(string path, ConvLayer conv, LinearLayer fc)
        {
            if (!File.Exists(path))
            {
                throw new FileNotFoundException($"Model file not found: {path}");
            }

            using var fs = new FileStream(path, FileMode.Open);
            using var br = new BinaryReader(fs);

            LoadTensor(br, conv.Kernels.DataView);

            // See SaveModel: read the bias back in the same order it is written.
            if (conv.Bias != null)
            {
                LoadTensor(br, conv.Bias.DataView);
            }

            LoadTensor(br, fc.Weights.DataView);
            LoadTensor(br, fc.Bias.DataView); // Zmieniono Biases na Bias
        }

        private static void SaveTensor(BinaryWriter bw, TensorSpan<float> view) // TensorSpan zamiast TensorView
        {
            bw.Write(view.Rank);

            for (var i = 0; i < view.Rank; i++)
            {
                bw.Write(view.GetDim(i));
            }

            var data = view.AsReadOnlySpan();

            for (var i = 0; i < data.Length; i++)
            {
                bw.Write(data[i]);
            }
        }

        private static void LoadTensor(BinaryReader br, TensorSpan<float> view) // TensorSpan zamiast TensorView
        {
            var rank = br.ReadInt32();

            // Checked BEFORE the array is sized, and the order is the defect. The rank comparison existed
            // but sat after `new int[rank]` and its read loop, so a file declaring a huge or negative rank
            // got its allocation and its loop first and met the guard afterwards — the guard was there and
            // the file went around it.
            if (rank != view.Rank)
            {
                throw new OverfitFormatException(
                    $"Tensor rank mismatch. File: {rank}, model: {view.Rank}.");
            }

            var fileShape = new int[rank];

            for (var i = 0; i < rank; i++)
            {
                fileShape[i] = br.ReadInt32();
            }

            for (var i = 0; i < rank; i++)
            {
                if (fileShape[i] != view.GetDim(i))
                {
                    throw new OverfitFormatException(
                        $"Dimension mismatch at index {i}. File: {fileShape[i]}, model: {view.GetDim(i)}.");
                }
            }

            var data = view.AsSpan();
            for (var i = 0; i < data.Length; i++)
            {
                data[i] = br.ReadSingle();
            }
        }
    }
}