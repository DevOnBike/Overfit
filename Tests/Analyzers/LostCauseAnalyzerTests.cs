// Copyright (c) 2026 DevOnBike.
// This file is part of DevonBike Overfit.
// DevonBike Overfit is licensed under the GNU AGPLv3.
// For commercial licensing options, contact: devonbike@gmail.com

using DevOnBike.Overfit.Analyzers;

namespace DevOnBike.Overfit.Tests.Analyzers
{
    /// <summary>
    /// OVERFIT050 - a catch block that throws a new exception and drops the one it caught.
    ///
    /// <para><b>The rule reported ZERO sites in this tree when it was ported on 2026-12-30.</b> That number
    /// means nothing on its own, so it was measured against a probe first: a deliberate
    /// <c>throw new InvalidOperationException("probe")</c> inside a <c>catch (FormatException)</c> was
    /// compiled in <c>Sources/Server.AspNet</c> and the rule reported it. The rule is capable; the tree is
    /// clean. These tests keep both halves of that statement true after an edit.</para>
    ///
    /// <para>The loaders are why the clean result is worth guarding. <c>OverfitFormatException</c> is thrown
    /// from parse paths that catch <c>IOException</c> and <c>EndOfStreamException</c>, and a wrapper that
    /// dropped the cause would leave a corrupt-model report with no byte offset and no stack.</para>
    /// </summary>
    public sealed class LostCauseAnalyzerTests
    {
        /// <summary>The defect: a new exception with no inner exception.</summary>
        [Fact]
        public void ANewExceptionWithoutItsCauseIsReported()
        {
            Assert.Equal(["OVERFIT050"], Run("""
                catch (FormatException)
                {
                    throw new InvalidOperationException("bad input");
                }
                """));
        }

        /// <summary>
        /// Naming the caught exception is not enough. The declaration exists, but nothing hands the whole
        /// exception on, so the stack trace still dies here.
        /// </summary>
        [Fact]
        public void ReadingOnlyTheMessageIsStillReported()
        {
            Assert.Equal(["OVERFIT050"], Run("""
                catch (FormatException ex)
                {
                    throw new InvalidOperationException("bad input: " + ex.Message);
                }
                """));
        }

        /// <summary>The fix: the caught exception becomes the inner exception.</summary>
        [Fact]
        public void AnInnerExceptionIsNotReported()
        {
            Assert.Empty(Run("""
                catch (FormatException ex)
                {
                    throw new InvalidOperationException("bad input", ex);
                }
                """));
        }

        /// <summary>A bare rethrow keeps everything, so there is nothing to report.</summary>
        [Fact]
        public void ARethrowIsNotReported()
        {
            Assert.Empty(Run("""
                catch (FormatException)
                {
                    throw;
                }
                """));
        }

        /// <summary>
        /// Handing the whole exception to a call counts as keeping it. This is the arm that stops the rule
        /// from firing on a block that logs the exception and then reports a domain failure.
        /// </summary>
        [Fact]
        public void HandingTheWholeExceptionToACallIsNotReported()
        {
            Assert.Empty(Run("""
                catch (FormatException ex)
                {
                    Record(ex);
                    throw new InvalidOperationException("bad input");
                }
                """));
        }

        /// <summary>
        /// An exception type with no inner-exception constructor cannot carry the cause, so reporting it
        /// would demand an edit the author cannot make.
        /// </summary>
        [Fact]
        public void AnExceptionThatCannotCarryACauseIsNotReported()
        {
            Assert.Empty(Run("""
                catch (FormatException)
                {
                    throw new Narrow();
                }
                """));
        }

        /// <summary>A throw outside any catch block is not this rule's business.</summary>
        [Fact]
        public void AThrowOutsideACatchIsNotReported()
        {
            var source = """
                using System;

                namespace N
                {
                    public static class C
                    {
                        public static void M()
                        {
                            throw new InvalidOperationException("plain");
                        }
                    }
                }
                """;

            Assert.Empty(AnalyzerHarness.Run(new LostCauseAnalyzer(), source));
        }

        private static IReadOnlyList<string> Run(string handler)
        {
            var source = $$"""
                using System;

                namespace N
                {
                    public sealed class Narrow : Exception
                    {
                        public Narrow()
                        {
                        }
                    }

                    public static class C
                    {
                        public static void Record(Exception ex)
                        {
                        }

                        public static int M(string text)
                        {
                            try
                            {
                                return int.Parse(text);
                            }
                            {{handler}}
                        }
                    }
                }
                """;

            return AnalyzerHarness.Run(new LostCauseAnalyzer(), source);
        }
    }
}
