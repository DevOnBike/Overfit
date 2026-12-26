// Copyright (c) 2026 DevOnBike.
// This file is part of DevonBike Overfit.
// DevonBike Overfit is licensed under the GNU AGPLv3.
// For commercial licensing options, contact: devonbike@gmail.com

using System.Buffers.Binary;
using System.Text;
using DevOnBike.Overfit.Audio;
using DevOnBike.Overfit.Exceptions;

namespace DevOnBike.Overfit.Tests.Audio
{
    /// <summary>
    /// <c>WavReader</c> reads the sample rate and the channel count as SIGNED integers straight out of the
    /// header, so a crafted or truncated file can carry zero or a negative value in either.
    ///
    /// <para><b>Neither was rejected before 2026-12-26, and neither failed where it was read.</b> A rate of
    /// 0 travelled as far as <c>AudioResampler.Resample</c>, whose <c>src.Length * dstRate / srcRate</c>
    /// divides by it. A negative channel count made <c>Decode</c>'s <c>interleaved.Length / channels</c>
    /// negative, and <c>new float[frames]</c> threw on the negative length. Both reported a fault in code
    /// that was working correctly on the input it was handed.</para>
    ///
    /// <para>The control arm matters as much as the rest: a valid header must still load. A guard that
    /// rejects a correct file is worse than the crash it replaced, because it is turned off wholesale.</para>
    /// </summary>
    public sealed class WavReaderHeaderValidationTests
    {
        /// <summary>The control: a correct header still loads, and the rate survives the round trip.</summary>
        [Fact]
        public void AValidHeaderStillLoads()
        {
            var wav = BuildPcm16Wav([0.0f, 0.5f, -0.5f, 1.0f], sampleRate: 16000, channels: 1);

            using var stream = new MemoryStream(wav);
            var samples = WavReader.ReadMono(stream, out var sampleRate);

            Assert.Equal(16000, sampleRate);
            Assert.Equal(4, samples.Length);
        }

        /// <summary>
        /// Rate 0 is the one that reached the resampler. It must be refused by the reader instead.
        /// </summary>
        [Fact]
        public void AZeroSampleRateIsRejectedByTheReader()
        {
            var wav = BuildPcm16Wav([0.1f, 0.2f], sampleRate: 0, channels: 1);

            using var stream = new MemoryStream(wav);
            var ex = Assert.Throws<OverfitFormatException>(
                () => WavReader.ReadMono(stream, out _));

            Assert.Contains("sample rate", ex.Message, StringComparison.OrdinalIgnoreCase);
        }

        [Fact]
        public void ANegativeSampleRateIsRejectedByTheReader()
        {
            var wav = BuildPcm16Wav([0.1f, 0.2f], sampleRate: -44100, channels: 1);

            using var stream = new MemoryStream(wav);
            var ex = Assert.Throws<OverfitFormatException>(
                () => WavReader.ReadMono(stream, out _));

            Assert.Contains("sample rate", ex.Message, StringComparison.OrdinalIgnoreCase);
        }

        /// <summary>
        /// The channel count is a 16-bit SIGNED field, so -2 is representable and was accepted: the existing
        /// guard tested <c>channels == 0</c> only.
        /// </summary>
        [Fact]
        public void ANegativeChannelCountIsRejectedByTheReader()
        {
            var wav = BuildPcm16Wav([0.1f, 0.2f, 0.3f, 0.4f], sampleRate: 16000, channels: -2);

            using var stream = new MemoryStream(wav);
            var ex = Assert.Throws<OverfitFormatException>(
                () => WavReader.ReadMono(stream, out _));

            Assert.Contains("channel", ex.Message, StringComparison.OrdinalIgnoreCase);
        }

        /// <summary>
        /// A 16-bit PCM WAV with the rate and channel count written as given, so a test can put a value in
        /// the header that a well-formed encoder never would.
        /// </summary>
        private static byte[] BuildPcm16Wav(float[] interleaved, int sampleRate, int channels)
        {
            var dataBytes = interleaved.Length * 2;
            using var ms = new MemoryStream();
            using var bw = new BinaryWriter(ms);

            bw.Write(Encoding.ASCII.GetBytes("RIFF"));
            bw.Write(36 + dataBytes);
            bw.Write(Encoding.ASCII.GetBytes("WAVE"));
            bw.Write(Encoding.ASCII.GetBytes("fmt "));
            bw.Write(16);                                   // fmt chunk size
            bw.Write((short)1);                             // PCM
            bw.Write((short)channels);
            bw.Write(sampleRate);
            bw.Write(sampleRate * channels * 2);            // byte rate
            bw.Write((short)(channels * 2));                // block align
            bw.Write((short)16);                            // bits per sample
            bw.Write(Encoding.ASCII.GetBytes("data"));
            bw.Write(dataBytes);

            Span<byte> s = stackalloc byte[2];

            foreach (var v in interleaved)
            {
                var q = (short)Math.Clamp((int)MathF.Round(v * 32768f), short.MinValue, short.MaxValue);
                BinaryPrimitives.WriteInt16LittleEndian(s, q);
                bw.Write(s);
            }

            bw.Flush();

            return ms.ToArray();
        }
    }
}
