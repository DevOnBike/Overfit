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
    /// OVERFIT048 - a <c>catch (Exception)</c> that also takes the cancellation of the work in its <c>try</c> block.
    ///
    /// <para>A call with a <c>CancellationToken</c> throws <c>OperationCanceledException</c> when the client goes
    /// away or the host stops. A general catch block logs it as an error and returns a failure, and the caller
    /// goes on with work that nobody waits for.</para>
    ///
    /// <para>The rule reads a catch block for each exception, when the <c>try</c> block awaits a call that gets a
    /// token. It is silent when the block has a filter, when an earlier block takes
    /// <c>OperationCanceledException</c>, and when the last statement of the block is a <c>throw</c>.</para>
    ///
    /// <para>Around <c>HttpClient</c> filter by the token, <c>when (!token.IsCancellationRequested)</c>, and not by
    /// the type of the exception: the time limit of the client is an <c>OperationCanceledException</c> too, and
    /// that one is a failure of the call.</para>
    /// </summary>
    [DiagnosticAnalyzer(LanguageNames.CSharp)]
    public sealed class SwallowedCancellationAnalyzer : DiagnosticAnalyzer
    {
        public const string DiagnosticId = "OVERFIT048";

        private const string CancellationTokenName = "System.Threading.CancellationToken";
        private const string CanceledExceptionName = "System.OperationCanceledException";

        private static readonly DiagnosticDescriptor Rule = new(
            DiagnosticId,
            title: "catch block takes the cancellation too",
            messageFormat:
                "This block also takes the cancellation of the awaited work - a request that ended or a host that "
                + "stops looks like an error, and the caller goes on; add 'when (!token.IsCancellationRequested)' "
                + "or an earlier 'catch (OperationCanceledException)'",
            category: "Reliability",
            defaultSeverity: DiagnosticSeverity.Warning,
            isEnabledByDefault: true,
            description:
                "A call with a CancellationToken throws OperationCanceledException when somebody cancels it. A "
                + "catch block for each exception turns that into an ordinary failure.");

        public override ImmutableArray<DiagnosticDescriptor> SupportedDiagnostics { get; } = [Rule];

        public override void Initialize(AnalysisContext context)
        {
            context.ConfigureGeneratedCodeAnalysis(GeneratedCodeAnalysisFlags.None);
            context.EnableConcurrentExecution();
            context.RegisterSyntaxNodeAction(Analyze, SyntaxKind.CatchClause);
        }

        private static void Analyze(SyntaxNodeAnalysisContext context)
        {
            var clause = (CatchClauseSyntax)context.Node;

            if (clause.Parent is not TryStatementSyntax statement
                || clause.Filter != null
                || clause.Block.Statements.LastOrDefault() is ThrowStatementSyntax
                || !TakesEachException(context, clause))
            {
                return;
            }

            var isTakenBefore = statement.Catches
                .TakeWhile(x => x != clause)
                .Any(x => IsOrDerivesFrom(GetCaughtType(context, x), CanceledExceptionName));

            if (isTakenBefore || !AwaitsWorkWithToken(context, statement.Block))
            {
                return;
            }

            var location = clause.Declaration?.GetLocation() ?? clause.CatchKeyword.GetLocation();

            context.ReportDiagnostic(Diagnostic.Create(Rule, location));
        }

        private static bool TakesEachException(SyntaxNodeAnalysisContext context, CatchClauseSyntax clause)
        {
            return clause.Declaration == null
                || GetCaughtType(context, clause)?.ToDisplayString() is "System.Exception" or "System.SystemException";
        }

        private static ITypeSymbol? GetCaughtType(SyntaxNodeAnalysisContext context, CatchClauseSyntax clause)
        {
            return clause.Declaration == null
                ? null
                : context.SemanticModel.GetTypeInfo(clause.Declaration.Type, context.CancellationToken).Type;
        }

        private static bool IsOrDerivesFrom(ITypeSymbol? type, string name)
        {
            for (var current = type; current != null; current = current.BaseType)
            {
                if (current.ToDisplayString() == name)
                {
                    return true;
                }
            }

            return false;
        }

        private static bool AwaitsWorkWithToken(SyntaxNodeAnalysisContext context, BlockSyntax block)
        {
            foreach (var node in block.DescendantNodes(IsSameFunction))
            {
                var awaited = node switch
                {
                    AwaitExpressionSyntax expression => expression.Expression,
                    ForEachStatementSyntax loop when loop.AwaitKeyword.IsKind(SyntaxKind.AwaitKeyword) => loop.Expression,
                    _ => null
                };

                if (awaited != null && awaited.DescendantNodes(IsSameFunction).OfType<ArgumentSyntax>().Any(x => IsToken(context, x)))
                {
                    return true;
                }
            }

            return false;
        }

        // A lambda and a local function run at another time: their calls are not calls of this block.
        private static bool IsSameFunction(SyntaxNode node)
        {
            return node is not AnonymousFunctionExpressionSyntax and not LocalFunctionStatementSyntax;
        }

        // CancellationToken.None and `default` never cancel.
        private static bool IsToken(SyntaxNodeAnalysisContext context, ArgumentSyntax argument)
        {
            if (argument.Expression is LiteralExpressionSyntax or DefaultExpressionSyntax
                || argument.Expression is MemberAccessExpressionSyntax { Name.Identifier.ValueText: "None" })
            {
                return false;
            }

            return context.SemanticModel.GetTypeInfo(argument.Expression, context.CancellationToken).Type?.ToDisplayString()
                == CancellationTokenName;
        }
    }
}
