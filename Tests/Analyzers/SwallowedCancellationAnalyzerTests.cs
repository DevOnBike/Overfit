// Copyright (c) 2026 DevOnBike.
// This file is part of DevonBike Overfit.
// DevonBike Overfit is licensed under the GNU AGPLv3.
// For commercial licensing options, contact: devonbike@gmail.com

using DevOnBike.Overfit.Analyzers;

namespace DevOnBike.Overfit.Tests.Analyzers
{
    /// <summary>
    /// OVERFIT048 - a catch block that also takes the cancellation of the work it wraps.
    ///
    /// <para><b>The rule reported three real sites in this tree when it was ported on 2026-12-30, and all
    /// three are now closed</b> - one in <c>Sources/Anomalies/Alerting/AlertEngine.cs</c> and two in one
    /// <c>Sources/Server.AspNet</c> request handler. The handler pair is the shape that costs money: a client
    /// that hangs up makes <c>ctx.RequestAborted</c> fire, a broad catch turns that into
    /// <c>502 Bad Gateway</c>, and the component's own metrics then blame an upstream that never failed.
    /// The repository therefore holds the rule at ZERO sites; these arms are what keeps it honest.</para>
    ///
    /// <para>These tests pin the four exits the rule must honour, because each is a legitimate shape that a
    /// false report would punish: a filter, an earlier <c>OperationCanceledException</c> arm, a block that
    /// ends with <c>throw;</c>, and a try that never passes a live token.</para>
    /// </summary>
    public sealed class SwallowedCancellationAnalyzerTests
    {
        /// <summary>The defect: a broad catch over awaited work that carries a live token.</summary>
        [Fact]
        public void ABroadCatchOverCancellableWorkIsReported()
        {
            Assert.Equal(["OVERFIT048"], Run("""
                try
                {
                    await Work(ct).ConfigureAwait(false);
                }
                catch (Exception)
                {
                }
                """));
        }

        /// <summary>A catch with no declaration takes everything, so it takes the cancellation too.</summary>
        [Fact]
        public void ACatchWithoutADeclarationIsReported()
        {
            Assert.Equal(["OVERFIT048"], Run("""
                try
                {
                    await Work(ct).ConfigureAwait(false);
                }
                catch
                {
                }
                """));
        }

        /// <summary>A filter on the token is the fix the message proposes, so it must be silent.</summary>
        [Fact]
        public void AFilterOnTheTokenIsNotReported()
        {
            Assert.Empty(Run("""
                try
                {
                    await Work(ct).ConfigureAwait(false);
                }
                catch (Exception) when (!ct.IsCancellationRequested)
                {
                }
                """));
        }

        /// <summary>An earlier arm for the cancellation is the other fix the message proposes.</summary>
        [Fact]
        public void AnEarlierCancellationArmIsNotReported()
        {
            Assert.Empty(Run("""
                try
                {
                    await Work(ct).ConfigureAwait(false);
                }
                catch (OperationCanceledException)
                {
                    throw;
                }
                catch (Exception)
                {
                }
                """));
        }

        /// <summary>A block that rethrows does not hide anything.</summary>
        [Fact]
        public void ARethrowingBlockIsNotReported()
        {
            Assert.Empty(Run("""
                try
                {
                    await Work(ct).ConfigureAwait(false);
                }
                catch (Exception)
                {
                    throw;
                }
                """));
        }

        /// <summary>
        /// No live token in the try, so no cancellation can arrive. This arm is why the rule does not fire on
        /// the hundreds of ordinary broad catches in this repository.
        /// </summary>
        [Fact]
        public void AwaitedWorkWithoutATokenIsNotReported()
        {
            Assert.Empty(Run("""
                try
                {
                    await WorkWithoutAToken().ConfigureAwait(false);
                }
                catch (Exception)
                {
                }
                """));
        }

        /// <summary>
        /// <c>CancellationToken.None</c> never cancels. The rule reads the argument rather than its type, and
        /// this pins that distinction.
        /// </summary>
        [Fact]
        public void APassedNoneIsNotReported()
        {
            Assert.Empty(Run("""
                try
                {
                    await Work(CancellationToken.None).ConfigureAwait(false);
                }
                catch (Exception)
                {
                }
                """));
        }

        /// <summary>A narrow catch cannot reach <c>OperationCanceledException</c> at all.</summary>
        [Fact]
        public void ANarrowCatchIsNotReported()
        {
            Assert.Empty(Run("""
                try
                {
                    await Work(ct).ConfigureAwait(false);
                }
                catch (InvalidOperationException)
                {
                }
                """));
        }

        private static IReadOnlyList<string> Run(string body)
        {
            var source = $$"""
                using System;
                using System.Threading;
                using System.Threading.Tasks;

                namespace N
                {
                    public static class C
                    {
                        public static Task Work(CancellationToken ct) => Task.CompletedTask;

                        public static Task WorkWithoutAToken() => Task.CompletedTask;

                        public static async Task Run(CancellationToken ct)
                        {
                            {{body}}
                        }
                    }
                }
                """;

            return AnalyzerHarness.Run(new SwallowedCancellationAnalyzer(), source);
        }
    }
}
