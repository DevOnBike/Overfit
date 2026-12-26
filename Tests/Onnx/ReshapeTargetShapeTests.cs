// Copyright (c) 2026 DevOnBike.
// This file is part of DevonBike Overfit.
// DevonBike Overfit is licensed under the GNU AGPLv3.
// For commercial licensing options, contact: devonbike@gmail.com

using DevOnBike.Overfit.DeepLearning.Abstractions;
using DevOnBike.Overfit.Exceptions;
using DevOnBike.Overfit.Onnx;
using DevOnBike.Overfit.Onnx.Operators;
using DevOnBike.Overfit.Onnx.Schema;

namespace DevOnBike.Overfit.Tests.Onnx
{
    /// <summary>
    /// <c>Reshape</c> resolves a <c>-1</c> dimension by dividing the input's element count by the product of
    /// the dimensions it does know.
    ///
    /// <para><b>A target shape of <c>[0, -1]</c> makes that product zero, and the division was unguarded
    /// until 2026-12-26.</b> The shape is legal ONNX — <c>0</c> means "copy this dimension from the input"
    /// in the operator's own specification — so it arrives from a valid file written by another tool, not
    /// only from a corrupt one. It reached the importer as a <c>DivideByZeroException</c> naming no file,
    /// no node and no shape.</para>
    ///
    /// <para>Rejecting it is the right answer rather than guessing one: a <c>-1</c> cannot be resolved
    /// against a zero product, and inventing a dimension would produce a model that runs and is wrong.</para>
    /// </summary>
    public sealed class ReshapeTargetShapeTests
    {
        [Fact]
        public void AZeroProductBesideMinusOneIsRejectedAndNotDividedBy()
        {
            var ex = Assert.Throws<OverfitFormatException>(
                () => BuildReshape(inputShape: [1, 4, 4], target: [0, -1]));

            Assert.Contains("-1", ex.Message);
        }

        /// <summary>Several zeros do not change the answer; the product is still zero.</summary>
        [Fact]
        public void SeveralZerosBesideMinusOneAreAlsoRejected()
        {
            Assert.Throws<OverfitFormatException>(
                () => BuildReshape(inputShape: [2, 3, 4], target: [0, 0, -1]));
        }

        /// <summary>
        /// The control arm. A resolvable <c>-1</c> must still resolve, or the guard has replaced a crash
        /// with a refusal to load correct models.
        /// </summary>
        [Fact]
        public void AResolvableMinusOneStillResolves()
        {
            var module = BuildReshape(inputShape: [1, 4, 4], target: [1, -1]);

            Assert.NotNull(module);
        }

        /// <summary>A target with no <c>-1</c> never reaches the division at all.</summary>
        [Fact]
        public void ATargetWithoutMinusOneIsUnaffectedByTheGuard()
        {
            var module = BuildReshape(inputShape: [1, 4, 4], target: [1, 16]);

            Assert.NotNull(module);
        }

        private static IModule? BuildReshape(int[] inputShape, long[] target)
        {
            var node = new OnnxNode
            {
                Name = "reshape",
                OpType = "Reshape",
                Inputs = ["x", "shape"],
                Outputs = ["y"],
            };

            var shapes = new OnnxShapeContext();
            shapes.SetShape("x", inputShape);

            var initializers = new Dictionary<string, OnnxTensor>
            {
                ["shape"] = new OnnxTensor
                {
                    Name = "shape",
                    Dims = [target.Length],
                    Int64Data = target,
                },
            };

            return ReshapeOperator.Build(node, initializers, shapes);
        }
    }
}
