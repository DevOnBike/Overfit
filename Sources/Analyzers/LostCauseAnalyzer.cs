// Copyright (c) 2026 DevOnBike.
// This file is part of DevonBike Overfit.
// DevonBike Overfit is licensed under the GNU AGPLv3.
// For commercial licensing options, contact: devonbike@gmail.com

using System.Collections.Immutable;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Diagnostics;
using Microsoft.CodeAnalysis.Operations;

namespace DevOnBike.Overfit.Analyzers
{
    /// <summary>
    /// OVERFIT050 - a catch block throws a new exception and does not give it the caught one.
    ///
    /// <para>The log then shows where the new exception comes from, and not what went wrong. Give the caught exception as
    /// the inner exception.</para>
    ///
    /// <para>The rule is silent when the block hands the caught exception on in another way (a log line, for example),
    /// and when the new type has no constructor for an inner exception.</para>
    /// </summary>
    [DiagnosticAnalyzer(LanguageNames.CSharp)]
    public sealed class LostCauseAnalyzer : DiagnosticAnalyzer
    {
        public const string DiagnosticId = "OVERFIT050";

        private static readonly DiagnosticDescriptor Rule = new(
            DiagnosticId,
            title: "new exception without its cause",
            messageFormat: "This {0} loses the exception that the block caught - the log will not show the cause; give it as the inner exception",
            category: "Reliability",
            defaultSeverity: DiagnosticSeverity.Warning,
            isEnabledByDefault: true,
            description: "A new exception with no inner exception drops the message and the stack trace of the real error.");

        public override ImmutableArray<DiagnosticDescriptor> SupportedDiagnostics { get; } = [Rule];

        public override void Initialize(AnalysisContext context)
        {
            context.ConfigureGeneratedCodeAnalysis(GeneratedCodeAnalysisFlags.None);
            context.EnableConcurrentExecution();
            context.RegisterOperationAction(Analyze, OperationKind.CatchClause);
        }

        private static void Analyze(OperationAnalysisContext context)
        {
            var clause = (ICatchClauseOperation)context.Operation;

            var lost = clause.Handler.Descendants()
                .OfType<IThrowOperation>()
                .Select(x => x.Exception is IConversionOperation conversion ? conversion.Operand : x.Exception)
                .OfType<IObjectCreationOperation>()
                .Where(x => TakesInnerException(x.Type))
                .ToList();

            // a `throw;` in another branch of the block does not help this branch
            if (lost.Count == 0 || CaughtException.IsHandedOn(clause))
            {
                return;
            }

            foreach (var creation in lost)
            {
                context.ReportDiagnostic(Diagnostic.Create(Rule, creation.Syntax.GetLocation(), creation.Type!.Name));
            }
        }

        private static bool TakesInnerException(ITypeSymbol? type)
        {
            return type is INamedTypeSymbol named
                && named.InstanceConstructors.Any(x => x.DeclaredAccessibility == Accessibility.Public
                    && x.Parameters.Any(p => IsException(p.Type)));
        }

        // not ToDisplayString(): .NET marks the parameter as nullable, and the text is then "System.Exception?"
        private static bool IsException(ITypeSymbol type)
        {
            return type is { Name: "Exception", ContainingNamespace: { Name: "System", ContainingNamespace.IsGlobalNamespace: true } };
        }
    }
}
