// Copyright (c) 2026 DevOnBike.
// This file is part of DevonBike Overfit.
// DevonBike Overfit is licensed under the GNU AGPLv3.
// For commercial licensing options, contact: devonbike@gmail.com

using DevOnBike.Overfit.Data.Serialization;
using DevOnBike.Overfit.DeepLearning;

namespace DevOnBike.Overfit.Tests.Data
{
    /// <summary>
    /// <c>ModelSerializer</c> wrote the convolution kernels and the linear layer but never
    /// <c>conv.Bias</c>, and <c>LoadModel</c> never read it back.
    ///
    /// <para><b>The round trip reported success and returned a different model.</b> A trained
    /// convolution bias was dropped on save; on load the fresh layer kept its zero initialisation. No
    /// exception, no short read, no size mismatch -- the file was simply missing a tensor nobody
    /// compared.</para>
    ///
    /// <para>The control arm matters as much as the regression arm here, because the fix changes the file
    /// layout. A layer built with <c>useBias: false</c> must still round-trip exactly as before, since
    /// that is the only configuration whose files were ever written correctly.</para>
    /// </summary>
    public sealed class ModelSerializerConvBiasTests : IDisposable
    {
        private readonly string _dir = Directory.CreateTempSubdirectory("overfit-serializer-").FullName;

        public void Dispose() => Directory.Delete(_dir, recursive: true);

        [Fact]
        public void ATrainedConvolutionBiasSurvivesTheRoundTrip()
        {
            var path = Path.Combine(_dir, "with-bias.bin");

            using (var conv = NewConv(useBias: true))
            using (var fc = new LinearLayer(4, 2))
            {
                Assert.NotNull(conv.Bias);

                var bias = conv.Bias!.DataView.AsSpan();

                for (var i = 0; i < bias.Length; i++)
                {
                    bias[i] = 0.25f + (i * 0.5f);
                }

                ModelSerializer.SaveModel(path, conv, fc);
            }

            using var loadedConv = NewConv(useBias: true);
            using var loadedFc = new LinearLayer(4, 2);

            ModelSerializer.LoadModel(path, loadedConv, loadedFc);

            var restored = loadedConv.Bias!.DataView.AsReadOnlySpan();

            // Before the fix every one of these was 0f, the layer's own initialisation.
            for (var i = 0; i < restored.Length; i++)
            {
                Assert.Equal(0.25f + (i * 0.5f), restored[i], 6);
            }
        }

        [Fact]
        public void AConvolutionWithoutABiasStillRoundTripsTheRest()
        {
            var path = Path.Combine(_dir, "no-bias.bin");

            using (var conv = NewConv(useBias: false))
            using (var fc = new LinearLayer(4, 2))
            {
                Assert.Null(conv.Bias);

                var kernels = conv.Kernels.DataView.AsSpan();

                for (var i = 0; i < kernels.Length; i++)
                {
                    kernels[i] = i * 0.125f;
                }

                ModelSerializer.SaveModel(path, conv, fc);
            }

            using var loadedConv = NewConv(useBias: false);
            using var loadedFc = new LinearLayer(4, 2);

            ModelSerializer.LoadModel(path, loadedConv, loadedFc);

            var restored = loadedConv.Kernels.DataView.AsReadOnlySpan();

            for (var i = 0; i < restored.Length; i++)
            {
                Assert.Equal(i * 0.125f, restored[i], 6);
            }
        }

        private static ConvLayer NewConv(bool useBias)
        {
            return new ConvLayer(
                inChannels: 1,
                outChannels: 2,
                h: 4,
                w: 4,
                kSize: 3,
                padding: 0,
                stride: 1,
                useBias: useBias);
        }
    }
}
