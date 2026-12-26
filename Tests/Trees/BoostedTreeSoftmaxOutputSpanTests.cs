// Copyright (c) 2026 DevOnBike.
// This file is part of DevonBike Overfit.
// DevonBike Overfit is licensed under the GNU AGPLv3.
// For commercial licensing options, contact: devonbike@gmail.com

using DevOnBike.Overfit.Trees;

namespace DevOnBike.Overfit.Tests.Trees
{
    /// <summary>
    /// <para><c>BoostedTreeModel.Predict</c> must transform exactly <c>NumGroups</c> elements of the
    /// destination span and must ignore whatever follows. Before 2026-12-26 the softmax objective
    /// normalised over the WHOLE span, so every element past <c>NumGroups</c> entered the denominator.</para>
    ///
    /// <para><b>This is the second instance of one defect, not a second defect.</b> It has the same root
    /// cause as the <c>StableSoftmax</c> defect fixed on the same day, and a sweep of every <c>.cs</c>
    /// file for that root cause is what found it. The cause is a validation that rejects a destination
    /// that is too SMALL and then uses the destination WHOLE: <c>PredictRawMargins</c> tests
    /// <c>margins.Length &lt; NumGroups</c>, writes only <c>NumGroups</c> elements, and then
    /// <c>Softmax(output)</c> read all of them.</para>
    ///
    /// <para><b>One difference from the StableSoftmax case, and it matters.</b> No caller inside this
    /// repository passes an oversized span to <c>Predict</c>, so this never produced a wrong number in
    /// our own code. It was reachable only by an external consumer of the public method — a caller who
    /// reuses one scratch buffer across models, or rounds a buffer up. The StableSoftmax defect was live
    /// through <c>InferenceEngine.Run</c>. Do not read this file as evidence that the product returned
    /// wrong tree predictions; it did not.</para>
    ///
    /// <para>The two untouched objectives are safe for structural reasons worth stating, so nobody
    /// "fixes" them: <c>Logistic</c> transforms <c>output[0]</c> alone, and <c>Identity</c> transforms
    /// nothing.</para>
    /// </summary>
    public sealed class BoostedTreeSoftmaxOutputSpanTests
    {
        private const int Groups = 3;
        private const int Features = 4;
        private const int OversizedBuffer = 32;

        /// <summary>
        /// A model with no trees at all. The base margins are then the raw margins exactly, so the test
        /// states a property of <c>Predict</c> and not of the tree traversal.
        /// </summary>
        private static BoostedTreeModel BuildTreelessSoftmaxModel()
        {
            return new BoostedTreeModel(
                numFeatures: Features,
                numGroups: Groups,
                objective: TreeObjective.Softmax,
                baseMargin: [2.0f, 1.0f, 0.1f],
                featureIndex: [],
                threshold: [],
                left: [],
                right: [],
                defaultLeft: [],
                treeRoot: [],
                treeGroup: []);
        }

        [Fact]
        public void Predict_SumsToOne_WhenOutputSpanIsExactlyNumGroups()
        {
            // CONTROL ARM. This passed before the fix too. It separates a real failure below from a
            // broken fixture.
            var model = BuildTreelessSoftmaxModel();
            var features = new float[Features];
            var output = new float[Groups];

            model.Predict(features, output);

            var sum = 0.0;

            for (var i = 0; i < Groups; i++)
            {
                sum += output[i];
            }

            Assert.Equal(1.0, sum, 5);
        }

        [Fact]
        public void Predict_SumsToOne_WhenOutputSpanIsLongerThanNumGroups()
        {
            var model = BuildTreelessSoftmaxModel();
            var features = new float[Features];
            var oversized = new float[OversizedBuffer];

            model.Predict(features, oversized);

            var sum = 0.0;

            for (var i = 0; i < Groups; i++)
            {
                sum += oversized[i];
            }

            Assert.Equal(1.0, sum, 5);
        }

        [Fact]
        public void Predict_MatchesTheExactSoftmax_WhenTheBufferTailHoldsStaleValues()
        {
            var model = BuildTreelessSoftmaxModel();
            var features = new float[Features];
            var oversized = new float[OversizedBuffer];

            for (var i = Groups; i < OversizedBuffer; i++)
            {
                oversized[i] = 7.0f;
            }

            model.Predict(features, oversized);

            // Softmax of the base margins, in double precision, computed without the subject's code.
            double[] margins = [2.0, 1.0, 0.1];
            var max = 2.0;
            var exps = new double[Groups];
            var total = 0.0;

            for (var i = 0; i < Groups; i++)
            {
                exps[i] = Math.Exp(margins[i] - max);
                total += exps[i];
            }

            for (var i = 0; i < Groups; i++)
            {
                Assert.Equal(exps[i] / total, oversized[i], 5);
            }
        }

        [Fact]
        public void Predict_LeavesTheTailUntouched_WhenOutputSpanIsLongerThanNumGroups()
        {
            // The destination past NumGroups belongs to the caller. Predict documents a length of
            // NumGroups, so it must not write outside that.
            var model = BuildTreelessSoftmaxModel();
            var features = new float[Features];
            var oversized = new float[OversizedBuffer];

            for (var i = Groups; i < OversizedBuffer; i++)
            {
                oversized[i] = 7.0f;
            }

            model.Predict(features, oversized);

            for (var i = Groups; i < OversizedBuffer; i++)
            {
                Assert.Equal(7.0f, oversized[i]);
            }
        }
    }
}
