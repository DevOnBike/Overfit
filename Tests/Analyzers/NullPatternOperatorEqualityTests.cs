// Copyright (c) 2026 DevOnBike.
// This file is part of DevonBike Overfit.
// DevonBike Overfit is licensed under the GNU AGPLv3.
// For commercial licensing options, contact: devonbike@gmail.com

using DevOnBike.Overfit.Analyzers;

namespace DevOnBike.Overfit.Tests.Analyzers
{
    /// <summary>
    /// OVERFIT044's one semantic hazard: <c>is null</c> bypasses a user-defined <c>operator ==</c>, and
    /// <c>== null</c> calls it. Where the operand's type declares one, the rewrite the rule asks for is not
    /// behaviour-preserving, and the answer is <c>(object?)x == null</c> instead.
    ///
    /// <para><b>These tests assert on the MESSAGE, not on the id.</b> The rule reports OVERFIT044 either
    /// way — the preference is unconditional — so an id-only assertion cannot tell the safe site from the
    /// unsafe one. That is why <c>AnalyzerHarness.RunMessages</c> exists.</para>
    ///
    /// <para>The silent cases matter as much as the loud one. A note on every <c>string</c> and every
    /// record would appear at nearly every site in this repository and would be skimmed past, which is how
    /// a rule that carries a real finding gets turned off wholesale.</para>
    /// </summary>
    public sealed class NullPatternOperatorEqualityTests
    {
        private const string MoneyType = """
            public sealed class Money
            {
                public static bool operator ==(Money a, Money b) => ReferenceEquals(a, b);
                public static bool operator !=(Money a, Money b) => !ReferenceEquals(a, b);
                public override bool Equals(object other) => false;
                public override int GetHashCode() => 0;
            }
            """;

        [Fact]
        public void AUserDefinedEqualityOperatorIsNamedInTheMessage()
        {
            var message = Single($$"""
                {{MoneyType}}

                public static class C
                {
                    public static bool M(Money value) => value is null;
                }
                """);

            Assert.Contains("'Money' declares operator ==", message);
            Assert.Contains("(object?)x == null", message);
        }

        /// <summary>The negated form must name the operator too, and point at <c>!=</c>.</summary>
        [Fact]
        public void TheNegatedFormNamesTheOperatorAndTheCorrectComparison()
        {
            var message = Single($$"""
                {{MoneyType}}

                public static class C
                {
                    public static bool M(Money value) => value is not null;
                }
                """);

            Assert.Contains("'Money' declares operator ==", message);
            Assert.Contains("'!= null' calls", message);
            Assert.Contains("(object?)x != null", message);
        }

        /// <summary>
        /// <b>Inherited, not declared.</b> The operator lives on the base; the operand is the derived type.
        /// Overload resolution still finds it, so the note must too — a check that only read
        /// <c>GetMembers</c> on the operand's own type would miss this and report the site as safe.
        /// </summary>
        [Fact]
        public void AnInheritedOperatorIsFoundThroughTheBaseChain()
        {
            var message = Single("""
                public class Account
                {
                    public static bool operator ==(Account a, Account b) => ReferenceEquals(a, b);
                    public static bool operator !=(Account a, Account b) => !ReferenceEquals(a, b);
                    public override bool Equals(object other) => false;
                    public override int GetHashCode() => 0;
                }

                public sealed class SavingsAccount : Account
                {
                }

                public static class C
                {
                    public static bool M(SavingsAccount value) => value is null;
                }
                """);

            Assert.Contains("'Account' declares operator ==", message);
        }

        /// <summary>
        /// Overload resolution on a type parameter reads its class constraint, so the note must too.
        ///
        /// <para>The constraint type is deliberately NOT sealed. The first version of this test reused the
        /// sealed <c>Money</c> above and failed with CS0701 inside the harness, not with a wrong message —
        /// a sealed class cannot be a generic constraint. The harness refuses a snippet that does not
        /// compile rather than returning an empty diagnostic list, which is what made that readable.</para>
        /// </summary>
        [Fact]
        public void ATypeParameterResolvesThroughItsConstraint()
        {
            var message = Single("""
                public class Currency
                {
                    public static bool operator ==(Currency a, Currency b) => ReferenceEquals(a, b);
                    public static bool operator !=(Currency a, Currency b) => !ReferenceEquals(a, b);
                    public override bool Equals(object other) => false;
                    public override int GetHashCode() => 0;
                }

                public static class C
                {
                    public static bool M<T>(T value) where T : Currency => value is null;
                }
                """);

            Assert.Contains("'Currency' declares operator ==", message);
        }

        [Fact]
        public void AnOrdinaryReferenceTypeIsReportedWithNoNote()
        {
            var message = Single("""
                public sealed class Plain
                {
                }

                public static class C
                {
                    public static bool M(Plain value) => value is null;
                }
                """);

            Assert.DoesNotContain("declares operator ==", message);
        }

        /// <summary>A record's <c>operator ==</c> is written by the compiler and handles null.</summary>
        [Fact]
        public void ARecordsCompilerWrittenOperatorIsNotNamed()
        {
            var message = Single("""
                public sealed record Point(int X, int Y);

                public static class C
                {
                    public static bool M(Point value) => value is null;
                }
                """);

            Assert.DoesNotContain("declares operator ==", message);
        }

        /// <summary><c>string</c> declares one, and it handles null.</summary>
        [Fact]
        public void StringIsNotNamed()
        {
            var message = Single("""
                public static class C
                {
                    public static bool M(string value) => value is null;
                }
                """);

            Assert.DoesNotContain("declares operator ==", message);
        }

        /// <summary>A nullable value compared with null is <c>!HasValue</c>; the struct's operator is
        /// not called, so naming it would send the reader to a rewrite they do not need.</summary>
        [Fact]
        public void ANullableValueTypeIsNotNamed()
        {
            var message = Single("""
                public struct Weight
                {
                    public static bool operator ==(Weight a, Weight b) => true;
                    public static bool operator !=(Weight a, Weight b) => false;
                    public override bool Equals(object other) => false;
                    public override int GetHashCode() => 0;
                }

                public static class C
                {
                    public static bool M(Weight? value) => value is null;
                }
                """);

            Assert.DoesNotContain("declares operator ==", message);
        }

        /// <summary>The single OVERFIT044 message for a snippet, wrapped in a namespace.</summary>
        private static string Single(string body)
        {
            var source = $$"""
                using System;

                namespace N
                {
                    {{body}}
                }
                """;

            var messages = AnalyzerHarness.RunMessages(new NullPatternAnalyzer(), source);

            return Assert.Single(messages);
        }
    }
}
