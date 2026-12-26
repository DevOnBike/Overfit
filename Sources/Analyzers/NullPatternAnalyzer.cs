// Copyright (c) 2026 DevOnBike.
// This file is part of DevonBike Overfit.
// DevonBike Overfit is licensed under the GNU AGPLv3.
// For commercial licensing options, contact: devonbike@gmail.com

using System.Collections.Immutable;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Diagnostics;

namespace DevOnBike.Overfit.Analyzers
{
    /// <summary>
    /// OVERFIT044 — the null patterns <c>x is null</c> and <c>x is not null</c>.
    ///
    /// <para><b>A readability decision by the project's maintainer</b>, on the same terms as OVERFIT042 and
    /// OVERFIT043: <c>== null</c> and <c>!= null</c> read better here and are what this codebase uses. 412
    /// sites at the time the decision was taken, which was known before it was taken.</para>
    ///
    /// <para><b>The two are NOT always equivalent, and this is the one place the rule could bite.</b>
    /// <c>is null</c> always tests reference (or default) equality; <c>== null</c> dispatches to a
    /// user-defined <c>operator ==</c> whenever the operand's type declares one, and no compiler warning
    /// marks the difference. A well-written operator short-circuits on a null operand, so the two agree —
    /// that is the case to expect, and it is what must be established before a site is swept rather than
    /// assumed. Where an operator does not short-circuit, the rewrite this rule asks for can change
    /// behaviour or throw. <b>When they disagree, the spelling that preserves the pattern's meaning is
    /// <c>(object?)x == null</c> or <c>ReferenceEquals(x, null)</c></b> — both bypass the operator. One of
    /// those, not the pattern, is the answer at such a site.</para>
    ///
    /// <para><b>The overload does not have to live in this repository, and that is the easy mistake.</b>
    /// Surveyed in <c>Sources</c>: <b>exactly one</b> user-defined <c>operator ==</c> exists —
    /// <c>Anomalies/Contracts/GuardCycleOutcome.cs</c>, on a value type, where a null comparison does not
    /// arise. That survey is necessary and <b>not sufficient</b>, because a REFERENCED type supplies
    /// operators too, and one already reaches a swept site: <c>Microsoft.CodeAnalysis.Location</c> declares
    /// <c>operator ==</c> and is the declared type of a local in <c>OneTopLevelTypePerFileAnalyzer</c>. It
    /// was exercised against the pattern on both a null and a non-null operand, in both directions, before
    /// that site was converted; it short-circuits, so the two agree and the swap is behaviour-preserving.
    /// <b>The check belongs to the operand's TYPE, not to the repository</b> — read the operator, or run it
    /// against the pattern, and only then swap.</para>
    ///
    /// <para><b>The rule performs that check itself since 2026-12-26, so the reader no longer has to.</b>
    /// It still reports every null pattern — the preference is unconditional — but where the operand's
    /// type declares a user-defined <c>operator ==</c>, the message names the declaring type and gives
    /// <c>(object?)x == null</c> as the spelling to use instead. Ported from the same rule in a sibling
    /// repository, which had the check this one only described. Four cases are deliberately silent because
    /// naming them at every site would bury the sites that matter: a value type (a nullable value compared
    /// with null is <c>!HasValue</c>, and the struct's operator is not called), <c>string</c> and the
    /// delegate types (their operators handle null), and a record's compiler-written operator
    /// (<c>IsImplicitlyDeclared</c>, and it handles null). A type parameter is resolved through its
    /// constraints, because overload resolution looks at the class constraint.</para>
    ///
    /// <para>Only null patterns are flagged. <c>is string s</c>, <c>is > 0</c>, <c>is { Count: 0 }</c> and
    /// the rest of pattern matching are untouched — the objection was to this spelling of a null check, not
    /// to patterns.</para>
    /// </summary>
    [DiagnosticAnalyzer(LanguageNames.CSharp)]
    public sealed class NullPatternAnalyzer : DiagnosticAnalyzer
    {
        public const string DiagnosticId = "OVERFIT044";

        /// <summary>The em dash used in this rule's note, matching the rest of the ladder.</summary>
        private const string Dash = "—";

        private static readonly DiagnosticDescriptor Rule = new(
            DiagnosticId,
            title: "null pattern",
            messageFormat:
                "'is {0}null' is not the spelling used in this codebase — write '{1} null'{2}",
            category: "Design",
            defaultSeverity: DiagnosticSeverity.Warning,
            isEnabledByDefault: true,
            description:
                "A readability decision by the project's maintainer. Note the one semantic difference: a "
                + "pattern bypasses a user-defined operator ==, which a comparison calls. Where the "
                + "operand's type declares one, the message names that type and gives the spelling that "
                + "preserves the pattern's meaning, because the rewrite is not behaviour-preserving there.");

        public override ImmutableArray<DiagnosticDescriptor> SupportedDiagnostics { get; } = [Rule];

        public override void Initialize(AnalysisContext context)
        {
            context.ConfigureGeneratedCodeAnalysis(GeneratedCodeAnalysisFlags.None);
            context.EnableConcurrentExecution();
            context.RegisterSyntaxNodeAction(Analyze, SyntaxKind.IsPatternExpression);
        }

        private static void Analyze(SyntaxNodeAnalysisContext context)
        {
            var expression = (IsPatternExpressionSyntax)context.Node;
            var pattern = expression.Pattern;
            var negated = false;

            // `is not null` is a unary pattern wrapping the constant one.
            if (pattern is UnaryPatternSyntax unary && unary.OperatorToken.IsKind(SyntaxKind.NotKeyword))
            {
                pattern = unary.Pattern;
                negated = true;
            }

            if (pattern is not ConstantPatternSyntax constant
                || !constant.Expression.IsKind(SyntaxKind.NullLiteralExpression))
            {
                return;
            }

            var comparison = negated ? "!=" : "==";
            var owner = FindEqualityOperatorOwner(context, expression.Expression);

            // The preference is unconditional, so the diagnostic is always reported. The note only
            // changes WHICH rewrite is correct at this site.
            var note = owner == null
                ? string.Empty
                : " " + Dash + " but '" + owner.ToDisplayString(SymbolDisplayFormat.MinimallyQualifiedFormat)
                    + "' declares operator ==, which '" + comparison + " null' calls and the pattern does not: "
                    + "write '(object?)x " + comparison + " null' instead, which preserves the pattern's meaning";

            context.ReportDiagnostic(Diagnostic.Create(
                Rule, expression.GetLocation(), negated ? "not " : string.Empty, comparison, note));
        }

        /// <summary>
        /// The type that declares the <c>operator ==</c> which <c>x == null</c> would call, or null when the
        /// comparison is a plain reference comparison and the rewrite is therefore behaviour-preserving.
        /// </summary>
        private static ITypeSymbol? FindEqualityOperatorOwner(
            SyntaxNodeAnalysisContext context, ExpressionSyntax operand)
        {
            var type = context.SemanticModel.GetTypeInfo(operand, context.CancellationToken).Type;

            if (type == null)
            {
                return null;
            }

            // Overload resolution on a type parameter looks at its class constraint, not at the parameter.
            if (type is ITypeParameterSymbol parameter)
            {
                foreach (var constraint in parameter.ConstraintTypes)
                {
                    var found = FindInBaseChain(constraint);

                    if (found != null)
                    {
                        return found;
                    }
                }

                return null;
            }

            return FindInBaseChain(type);
        }

        private static ITypeSymbol? FindInBaseChain(ITypeSymbol type)
        {
            // A nullable value compared with null is `!HasValue`; the struct's operator is not called.
            if (type.IsValueType)
            {
                return null;
            }

            for (var current = type; current != null; current = current.BaseType)
            {
                // The operators of string and of the delegate types handle null. Naming them at every
                // site would bury the sites where the note carries information.
                if (current.SpecialType is SpecialType.System_String
                    or SpecialType.System_Delegate
                    or SpecialType.System_MulticastDelegate
                    or SpecialType.System_Object)
                {
                    return null;
                }

                foreach (var member in current.GetMembers(WellKnownMemberNames.EqualityOperatorName))
                {
                    // IsImplicitlyDeclared: a record's operator, written by the compiler, handles null.
                    if (member is IMethodSymbol { MethodKind: MethodKind.UserDefinedOperator } method
                        && !method.IsImplicitlyDeclared)
                    {
                        return current;
                    }
                }
            }

            return null;
        }
    }
}
