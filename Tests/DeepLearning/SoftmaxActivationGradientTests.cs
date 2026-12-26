// Copyright (c) 2026 DevOnBike.
// This file is part of DevonBike Overfit.
// DevonBike Overfit is licensed under the GNU AGPLv3.
// For commercial licensing options, contact: devonbike@gmail.com

using DevOnBike.Overfit.Autograd;
using DevOnBike.Overfit.Tensors;
using DevOnBike.Overfit.Tensors.Core;
using Dl = DevOnBike.Overfit.DeepLearning;
using Ops = DevOnBike.Overfit.Ops;

namespace DevOnBike.Overfit.Tests.DeepLearning
{
    /// <summary>
    /// <c>SoftmaxActivation.Forward</c> recorded no tape operation until 2026-12-26.
    ///
    /// <para><b>The failure was silence, which is why it lasted.</b> The method computed the softmax
    /// correctly and returned a node carrying <c>input.RequiresGrad</c>, so the node reported itself as
    /// differentiable. It had no operation and no parent, so <c>graph.Backward</c> stopped there and every
    /// parameter upstream received exactly zero. Nothing threw, nothing warned, and a training run
    /// completed normally with the layers before the softmax frozen.</para>
    ///
    /// <para>Three arms, because one is not enough here. The finite-difference check is the oracle. The
    /// zero-gradient arm is the regression test that names the defect: it is the one that fails loudly if
    /// the <c>Record</c> call is ever removed again. The row-sum invariant is a property of the softmax
    /// Jacobian that holds for any input, so it catches a backward that is wired up but wrong.</para>
    ///
    /// <para><b>Each arm was proved capable by a mutation, and it took TWO mutations, because one arm
    /// cannot see the defect this file is named for.</b> Measured 2026-12-26:</para>
    /// <list type="bullet">
    ///   <item>Removing the <c>Record</c> call -- the original defect -- fails the finite-difference and
    ///   zero-gradient arms. The analytic gradient printed as exactly <c>0.0000E+000</c> at every index
    ///   sampled, which is the defect shown directly rather than inferred.</item>
    ///   <item>It does NOT fail the row-sum arm, and that is not a flaw to fix: a row of zeros sums to
    ///   zero, so the invariant is satisfied vacuously. An invariant arm cannot detect an ABSENT
    ///   computation, only a wrong one.</item>
    ///   <item>Dropping the <c>- dot</c> term instead -- a wrong Jacobian -- fails the finite-difference
    ///   and row-sum arms (row 0 summed to 8.8e-02) and PASSES the zero-gradient arm.</item>
    /// </list>
    /// <para>So the two mutations are complementary and neither arm is vacuous. Do not delete the row-sum
    /// arm because the first mutation leaves it green -- the second one is what it is there for.</para>
    /// </summary>
    public sealed class SoftmaxActivationGradientTests
    {
        private readonly ITestOutputHelper _out;

        public SoftmaxActivationGradientTests(ITestOutputHelper output) => _out = output;

        [Fact]
        public void Backward_PassesFiniteDifference()
        {
            const int rows = 4;
            const int cols = 8;
            const int n = rows * cols;

            var x = RandomVector(n, seed: 11);
            var target = RandomVector(n, seed: 12);

            using var xData = Storage(x);
            using var xNode = new AutogradNode(xData, new TensorShape(rows, cols), requiresGrad: true);
            using var tData = Storage(target);
            using var tNode = new AutogradNode(tData, new TensorShape(rows, cols), requiresGrad: false);

            var graph = new ComputationGraph(1 << 16);
            var module = new Dl.SoftmaxActivation();

            graph.Reset();
            xNode.GradView.AsSpan().Clear();

            var y = module.Forward(graph, xNode);
            var loss = Ops.TensorMath.MSELoss(graph, y, tNode);
            graph.Backward(loss);

            var analytic = xNode.GradView.AsReadOnlySpan().ToArray();

            float LossAt()
            {
                graph.Reset();
                var yy = module.Forward(graph, xNode);
                var ll = Ops.TensorMath.MSELoss(graph, yy, tNode);
                return ll.DataView.AsReadOnlySpan()[0];
            }

            // A MIXED tolerance, and the absolute term is not padding.
            //
            // A softmax gradient is y_i*(dy_i - dot): bounded by y_i <= 1 and carrying a cancelling term,
            // so many entries are naturally of order 1e-4 or smaller. The finite-difference estimate
            // cannot resolve them. Each LossAt() is a float32 value good to ~7 significant digits, the two
            // differ in their last digits, and dividing that difference by 2*eps = 2e-3 inflates the
            // residue. MEASURED here on 2026-12-26: at x[31] the analytic gradient is -6.7e-05 and the
            // estimate is -1.2e-04 -- a gap of 5.3e-05 -- while x[0], whose gradient is 130 times larger,
            // agrees to 0.8%. The error tracks the method's resolution, not the derivative.
            //
            // So the absolute term is the FD floor and the relative term is the real check. 6e-5 is above
            // the observed residue and far BELOW any wrong gradient: dropping the dot product, flipping
            // the sign or summing over the whole tensor instead of per row all move the result by about
            // its own magnitude, which is 1e-2 at the larger entries. The mutation run is what proves
            // that, not this comment -- and it did: reverting the Record call fails this arm.
            const float eps = 1e-3f;
            const double atol = 6e-5;
            const double rtol = 2e-2;

            var xs = xData.AsSpan();
            var worst = 0.0;
            var worstIdx = -1;

            foreach (var idx in new[] { 0, 3, 9, 15, 20, 31 })
            {
                var orig = xs[idx];
                xs[idx] = orig + eps;
                var lp = LossAt();
                xs[idx] = orig - eps;
                var lm = LossAt();
                xs[idx] = orig;

                var fd = (lp - lm) / (2 * eps);
                var an = analytic[idx];
                var gap = Math.Abs(fd - an);
                var budget = atol + (rtol * Math.Abs(an));

                if (gap / budget > worst)
                {
                    worst = gap / budget;
                    worstIdx = idx;
                }

                _out.WriteLine(
                    $"  x[{idx}]: analytic {an:E4}  fd {fd:E4}  gap {gap:E3}  budget {budget:E3}");
            }

            Assert.True(
                worst <= 1.0,
                $"softmax finite-difference mismatch at x[{worstIdx}]: the gap is {worst:F2} times its budget");
        }

        /// <summary>
        /// <b>The regression arm.</b> Before the fix every element of this array was exactly 0f. An
        /// assertion on a tolerance would have passed against that; only "not all zero" states the defect.
        /// </summary>
        [Fact]
        public void Backward_ProducesANonZeroGradient()
        {
            const int rows = 2;
            const int cols = 5;

            var x = RandomVector(rows * cols, seed: 21);
            var target = RandomVector(rows * cols, seed: 22);

            using var xData = Storage(x);
            using var xNode = new AutogradNode(xData, new TensorShape(rows, cols), requiresGrad: true);
            using var tData = Storage(target);
            using var tNode = new AutogradNode(tData, new TensorShape(rows, cols), requiresGrad: false);

            var graph = new ComputationGraph(1 << 16);

            graph.Reset();
            xNode.GradView.AsSpan().Clear();

            var y = new Dl.SoftmaxActivation().Forward(graph, xNode);
            var loss = Ops.TensorMath.MSELoss(graph, y, tNode);
            graph.Backward(loss);

            var grad = xNode.GradView.AsReadOnlySpan().ToArray();

            Assert.Contains(grad, g => g != 0f);
            _out.WriteLine($"  non-zero entries: {grad.Count(g => g != 0f)} of {grad.Length}");
        }

        /// <summary>
        /// Each row of a softmax sums to 1, so <c>Σ_i dx_i = Σ_i y_i·(dy_i − dot) = dot − dot = 0</c> for
        /// every row and every upstream gradient. A backward that is recorded but computed wrongly — a
        /// missing dot product, the wrong sign, the sum taken over the whole tensor instead of per row —
        /// breaks this, and the finite-difference arm alone would not say which.
        /// </summary>
        [Fact]
        public void EachRowsGradientSumsToZero()
        {
            const int rows = 3;
            const int cols = 7;

            var x = RandomVector(rows * cols, seed: 31);
            var target = RandomVector(rows * cols, seed: 32);

            using var xData = Storage(x);
            using var xNode = new AutogradNode(xData, new TensorShape(rows, cols), requiresGrad: true);
            using var tData = Storage(target);
            using var tNode = new AutogradNode(tData, new TensorShape(rows, cols), requiresGrad: false);

            var graph = new ComputationGraph(1 << 16);

            graph.Reset();
            xNode.GradView.AsSpan().Clear();

            var y = new Dl.SoftmaxActivation().Forward(graph, xNode);
            var loss = Ops.TensorMath.MSELoss(graph, y, tNode);
            graph.Backward(loss);

            var grad = xNode.GradView.AsReadOnlySpan();

            for (var r = 0; r < rows; r++)
            {
                double sum = 0;

                for (var c = 0; c < cols; c++)
                {
                    sum += grad[(r * cols) + c];
                }

                _out.WriteLine($"  row {r} gradient sum: {sum:E3}");
                Assert.True(Math.Abs(sum) < 1e-6, $"row {r} gradient sums to {sum:E3}, expected 0");
            }
        }

        private static TensorStorage<float> Storage(float[] data)
        {
            var s = new TensorStorage<float>(data.Length, clearMemory: false);
            data.CopyTo(s.AsSpan());
            return s;
        }

        private static float[] RandomVector(int n, int seed)
        {
            var r = new Random(seed);
            var v = new float[n];

            for (var i = 0; i < n; i++)
            {
                v[i] = (float)((r.NextDouble() * 4) - 2);
            }

            return v;
        }
    }
}
