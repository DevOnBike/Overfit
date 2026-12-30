// Copyright (c) 2026 DevOnBike.
// This file is part of DevonBike Overfit.
// DevonBike Overfit is licensed under the GNU AGPLv3.
// For commercial licensing options, contact: devonbike@gmail.com

using DevOnBike.Overfit.Analyzers;

namespace DevOnBike.Overfit.Tests.Analyzers
{
    /// <summary>
    /// OVERFIT051 - <c>default</c> inside a conditional whose result is a nullable value type.
    ///
    /// <para><b>The trap is a typing rule, not a typo.</b> In <c>int? x = flag ? 7 : default;</c> the
    /// compiler gives the conditional the type <c>int</c> from its other branch, and converts the whole
    /// expression to <c>int?</c> afterwards. So <c>default</c> is <c>default(int)</c>, which is <c>0</c>, and
    /// the <c>int?</c> always has a value. Every <c>HasValue</c> check downstream reads <c>true</c>, and a
    /// zero flows on as if somebody had measured it.</para>
    ///
    /// <para><b>The rule reported ZERO sites in this tree when it was ported on 2026-12-30.</b> Capability
    /// was measured separately with a probe compiled in <c>Sources/Server.AspNet</c>, which the rule
    /// reported. A zero from a rule that cannot fire and a zero from clean code look the same in a build
    /// log.</para>
    /// </summary>
    public sealed class NullableDefaultAnalyzerTests
    {
        /// <summary>The defect in a conditional expression.</summary>
        [Fact]
        public void ADefaultInAConditionalIsReported()
        {
            Assert.Equal(["OVERFIT051"], Run("int? M(bool flag) => flag ? 7 : default;"));
        }

        /// <summary>The same defect in a switch expression, which the rule reads the same way.</summary>
        [Fact]
        public void ADefaultInASwitchExpressionIsReported()
        {
            Assert.Equal(["OVERFIT051"], Run("""
                int? M(int code) => code switch
                {
                    1 => 7,
                    _ => default,
                };
                """));
        }

        /// <summary>
        /// <c>null</c> is what the author of the defect meant, and it compiles to a value-free
        /// <c>Nullable{int}</c>.
        /// </summary>
        [Fact]
        public void AnExplicitNullIsNotReported()
        {
            Assert.Empty(Run("int? M(bool flag) => flag ? 7 : (int?)null;"));
        }

        /// <summary>
        /// <c>default(int)</c> names its own type, so whoever wrote it chose the zero on purpose. Only the
        /// bare literal is reported, and this arm pins that line.
        /// </summary>
        [Fact]
        public void AnExplicitlyTypedDefaultIsNotReported()
        {
            Assert.Empty(Run("int? M(bool flag) => flag ? 7 : default(int);"));
        }

        /// <summary>
        /// For a reference type <c>default</c> already is <c>null</c>, so there is no surprise to report.
        /// </summary>
        [Fact]
        public void ADefaultForAReferenceTypeIsNotReported()
        {
            Assert.Empty(Run("string? M(bool flag) => flag ? \"a\" : default;"));
        }

        /// <summary>A conditional that is not converted to a nullable type is none of this rule's business.</summary>
        [Fact]
        public void APlainIntConditionalIsNotReported()
        {
            Assert.Empty(Run("int M(bool flag) => flag ? 7 : default;"));
        }

        /// <summary>
        /// Both branches already nullable: the conditional's own type is <c>int?</c>, so <c>default</c> is
        /// <c>default(int?)</c>, which IS null. No conversion happens, and nothing is reported.
        /// </summary>
        [Fact]
        public void ADefaultAgainstANullableBranchIsNotReported()
        {
            Assert.Empty(Run("int? M(bool flag, int? other) => flag ? other : default;"));
        }

        private static IReadOnlyList<string> Run(string member)
        {
            var source = $$"""
                using System;

                namespace N
                {
                    public sealed class C
                    {
                        public {{member}}
                    }
                }
                """;

            return AnalyzerHarness.Run(new NullableDefaultAnalyzer(), source);
        }
    }
}
