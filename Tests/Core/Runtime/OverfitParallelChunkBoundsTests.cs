// Copyright (c) 2026 DevOnBike.
// This file is part of DevonBike Overfit.
// DevonBike Overfit is licensed under the GNU AGPLv3.
// For commercial licensing options, contact: devonbike@gmail.com

using System.Runtime.CompilerServices;
using DevOnBike.Overfit.Runtime;

namespace DevOnBike.Overfit.Tests.Core.Runtime
{
    /// <summary>
    /// Asserts the one chunk property <see cref="OverfitParallelChunkGridTests"/> cannot observe:
    /// every delivered chunk satisfies <c>Start &lt;= End</c>.
    ///
    /// <para><b>FIXED 2026-12-22</b> by clamping Start as well as End in both dispatchers. Before the fix
    /// these arms failed: length 100 over 32 workers produced 6 inverted chunks, the first
    /// <c>[124, 100)</c>; 2 chunks per worker produced 13; length 1000 at 8 per worker produced 5. These
    /// tests are the regression guard.</para>
    ///
    /// <para><b>The defect that was.</b> <c>OverfitParallel.cs:1124</c> and <c>:1259</c> compute
    /// <c>perChunk = (totalWork + chunkCount - 1) / chunkCount</c> — rounding UP. <c>:1167</c> and
    /// <c>:1288</c> then compute <c>chunkStart = rangeStart + i * perChunk</c> with NO clamp, while only
    /// <c>chunkEnd</c> takes a <c>Math.Min</c> against <c>rangeEnd</c>. When
    /// <c>(chunkCount - 1) * perChunk &gt; totalWork</c>, the trailing chunks are handed out inverted.</para>
    ///
    /// <para><b>Why the existing grid test passes anyway.</b> Its probe is
    /// <c>for (var i = start; i &lt; end; i++)</c>, which runs zero times on an inverted chunk. The inverted
    /// chunks sit PAST the end of the range, so the earlier chunks still cover it exactly once and the
    /// coverage assertion holds. A coverage probe cannot see a chunk that covers nothing. That test already
    /// runs <c>length = 100</c> with up to 8 chunks per worker, so this is a blind spot on its own data and
    /// not a gap in its inputs.</para>
    ///
    /// <para><b>Who it bites.</b> A body that trusts <c>start</c> without comparing it to <c>end</c>.
    /// <c>SingleTokenProjectionKernel.cs:255</c> builds a span from the pair and throws on a negative
    /// length; that class is public.</para>
    /// </summary>
    public sealed class OverfitParallelChunkBoundsTests
    {
        private readonly unsafe struct BoundsContext
        {
            /// <summary>[0] inverted chunk count, [1] first bad start, [2] first bad end.</summary>
            public readonly int* Slots;

            public BoundsContext(int* slots)
            {
                Slots = slots;
            }
        }

        private static unsafe void BoundsBody(int start, int end, void* contextPtr)
        {
            ref readonly var context = ref Unsafe.AsRef<BoundsContext>(contextPtr);

            if (start <= end)
            {
                return;
            }

            if (Interlocked.Increment(ref context.Slots[0]) == 1)
            {
                Volatile.Write(ref context.Slots[1], start);
                Volatile.Write(ref context.Slots[2], end);
            }
        }

        private static unsafe (int Inverted, int FirstStart, int FirstEnd) RunAndCountInverted(
            int length, int maxWorkers, int chunksPerWorker)
        {
            var slots = new int[3];

            fixed (int* pointer = slots)
            {
                var context = new BoundsContext(pointer);

                OverfitParallel.For(
                    0, length, 1, maxWorkers, &BoundsBody, &context, chunksPerWorker);
            }

            return (slots[0], slots[1], slots[2]);
        }

        /// <summary>
        /// Smallest deterministic reproduction. 4 chunks over 5 items gives perChunk = 2, so chunk 3 is
        /// [6, 5). It needs only four workers, so it does not depend on this box's core count beyond that.
        /// </summary>
        [Fact]
        public unsafe void EveryChunkStartsAtOrBeforeItsEnd_FourChunksOverFiveItems()
        {
            // Capability before verdict: with fewer than 4 workers the cap collapses and this arm cannot
            // produce the shape at all, so a green result would say nothing about the defect.
            Assert.True(
                OverfitParallel.WorkerCount >= 4,
                $"this arm needs at least 4 workers to build 4 chunks; the box reports "
                + $"{OverfitParallel.WorkerCount}");

            var (inverted, firstStart, firstEnd) = RunAndCountInverted(
                length: 5, maxWorkers: 4, chunksPerWorker: 1);

            Assert.True(
                inverted == 0,
                $"{inverted} chunk(s) arrived with Start > End; the first was [{firstStart}, {firstEnd})");
        }

        /// <summary>
        /// The configuration <see cref="OverfitParallelChunkGridTests"/> already runs, on the same length.
        /// It is green there and red here, which is the point: the two tests probe different properties.
        /// </summary>
        [Theory]
        [InlineData(100, 1)]
        [InlineData(100, 2)]
        [InlineData(1000, 8)]
        public unsafe void EveryChunkStartsAtOrBeforeItsEnd_AtTheGridTestsOwnLengths(
            int length, int chunksPerWorker)
        {
            var (inverted, firstStart, firstEnd) = RunAndCountInverted(
                length, OverfitParallel.WorkerCount, chunksPerWorker);

            Assert.True(
                inverted == 0,
                $"length {length}, {chunksPerWorker} chunk(s) per worker, {OverfitParallel.WorkerCount} "
                + $"workers: {inverted} chunk(s) arrived with Start > End; the first was "
                + $"[{firstStart}, {firstEnd})");
        }

        /// <summary>
        /// Control arm. When the work divides evenly across the chunks there is no rounding slack, so no
        /// chunk can be pushed past the end. A red here would mean the fixture is wrong, not the dispatcher.
        /// </summary>
        [Fact]
        public unsafe void EveryChunkStartsAtOrBeforeItsEnd_WhenWorkDividesEvenly()
        {
            Assert.True(OverfitParallel.WorkerCount >= 4, "this arm needs at least 4 workers");

            var (inverted, firstStart, firstEnd) = RunAndCountInverted(
                length: 8, maxWorkers: 4, chunksPerWorker: 1);

            Assert.True(
                inverted == 0,
                $"{inverted} chunk(s) arrived with Start > End; the first was [{firstStart}, {firstEnd})");
        }
    }
}
