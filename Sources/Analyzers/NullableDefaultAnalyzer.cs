// Copyright (c) 2026 DevOnBike.
// This file is part of DevonBike Overfit.
// DevonBike Overfit is licensed under the GNU AGPLv3.
// For commercial licensing options, contact: devonbike@gmail.com

using System.Collections.Immutable;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.Diagnostics;
using Microsoft.CodeAnalysis.Operations;

namespace DevOnBike.Overfit.Analyzers
{
    /// <summary>
    /// OVERFIT051 - <c>condition ? value : default</c> goes into a nullable type, and <c>default</c> is not <c>null</c> there.
    ///
    /// <para>In <c>Guid? id = isOk ? guid : default;</c> the compiler first gives the whole expression the type
    /// <c>Guid</c>. So <c>default</c> is <c>Guid.Empty</c>, <c>0</c> or the year 1, and <c>HasValue</c> is true. Write
    /// <c>null</c> for no value, or the value itself (<c>Guid.Empty</c>, <c>0</c>) when that is the meaning.</para>
    /// </summary>
    [DiagnosticAnalyzer(LanguageNames.CSharp)]
    public sealed class NullableDefaultAnalyzer : DiagnosticAnalyzer
    {
        public const string DiagnosticId = "OVERFIT051";

        private static readonly DiagnosticDescriptor Rule = new(
            DiagnosticId,
            title: "default is not null here",
            messageFormat: "'default' is default({0}) here and not null, so the {0}? always has a value; write 'null', or the value that you mean",
            category: "Reliability",
            defaultSeverity: DiagnosticSeverity.Warning,
            isEnabledByDefault: true,
            description:
                "The compiler gives a conditional expression the type of its other branch before it converts it to "
                + "the nullable type. The literal default is then the zero value of that type.");

        public override ImmutableArray<DiagnosticDescriptor> SupportedDiagnostics { get; } = [Rule];

        public override void Initialize(AnalysisContext context)
        {
            context.ConfigureGeneratedCodeAnalysis(GeneratedCodeAnalysisFlags.None);
            context.EnableConcurrentExecution();
            context.RegisterOperationAction(Analyze, OperationKind.Conversion);
        }

        private static void Analyze(OperationAnalysisContext context)
        {
            var conversion = (IConversionOperation)context.Operation;

            if (conversion.Type?.OriginalDefinition.SpecialType != SpecialType.System_Nullable_T
                || conversion.Operand.Type is not { IsValueType: true } type
                || type.OriginalDefinition.SpecialType == SpecialType.System_Nullable_T)
            {
                return;
            }

            var branches = new List<IOperation?>(2);

            if (conversion.Operand is IConditionalOperation conditional)
            {
                branches.Add(conditional.WhenTrue);
                branches.Add(conditional.WhenFalse);
            }

            if (conversion.Operand is ISwitchExpressionOperation expression)
            {
                foreach (var arm in expression.Arms)
                {
                    branches.Add(arm.Value);
                }
            }

            // `default(Guid)` names its type, so its author knows the value: only the bare literal is reported
            foreach (var branch in branches)
            {
                if (branch == null || !branch.Syntax.IsKind(SyntaxKind.DefaultLiteralExpression))
                {
                    continue;
                }

                context.ReportDiagnostic(Diagnostic.Create(
                    Rule,
                    branch.Syntax.GetLocation(),
                    type.ToDisplayString(SymbolDisplayFormat.MinimallyQualifiedFormat)));
            }
        }
    }
}
