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
    /// OVERFIT049 - an endpoint of a native program (AOT) reads or answers with a type that no
    /// <c>JsonSerializerContext</c> of the project has.
    ///
    /// <para>The rules of .NET (IL2026, IL3050) report the serializer that uses reflection. They say nothing about
    /// this: <c>TypedResults.Ok(value)</c> is correct for the compiler, and the answer is an error 500 at the
    /// first request, because the program has no description of the type.</para>
    ///
    /// <para>The rule works in a project with <c>PublishAot</c> or <c>IsAotCompatible</c> (the property
    /// <c>EnableAotAnalyzer</c>), and nowhere else. It reads the value of a method of <c>TypedResults</c> and
    /// <c>Results</c>, and what a handler of <c>MapGet</c>, <c>MapPost</c> ... returns or takes with
    /// <c>[FromBody]</c>. A call that gives a <c>JsonTypeInfo</c> or a context itself is correct.</para>
    ///
    /// <para>The type must stand in <c>[JsonSerializable(typeof(...))]</c> exactly as in the call:
    /// <c>List&lt;T&gt;</c> and <c>IReadOnlyList&lt;T&gt;</c> are two types.</para>
    /// </summary>
    [DiagnosticAnalyzer(LanguageNames.CSharp)]
    public sealed class AotJsonTypeAnalyzer : DiagnosticAnalyzer
    {
        public const string DiagnosticId = "OVERFIT049";

        private const string AotProperty = "build_property.EnableAotAnalyzer";
        private const string ContextName = "System.Text.Json.Serialization.JsonSerializerContext";
        private const string SerializableName = "System.Text.Json.Serialization.JsonSerializableAttribute";
        private const string TypeInfoName = "System.Text.Json.Serialization.Metadata.JsonTypeInfo";
        private const string ResultName = "Microsoft.AspNetCore.Http.IResult";
        private const string FromBodyName = "Microsoft.AspNetCore.Mvc.FromBodyAttribute";
        private const string EndpointsName = "Microsoft.AspNetCore.Builder.EndpointRouteBuilderExtensions";

        private static readonly DiagnosticDescriptor Rule = new(
            DiagnosticId,
            title: "JSON type of an endpoint is not in a JsonSerializerContext",
            messageFormat:
                "'{0}' is not in a JsonSerializerContext of this project - a native program (AOT) has no "
                + "reflection, so the request ends with an error 500; add [JsonSerializable(typeof({0}))]",
            category: "Reliability",
            defaultSeverity: DiagnosticSeverity.Warning,
            isEnabledByDefault: true,
            description:
                "A native program reads and writes JSON only with the descriptions that the source generator "
                + "made. A type that is not listed is found at the first request, not by the compiler.");

        public override ImmutableArray<DiagnosticDescriptor> SupportedDiagnostics { get; } = [Rule];

        public override void Initialize(AnalysisContext context)
        {
            context.ConfigureGeneratedCodeAnalysis(GeneratedCodeAnalysisFlags.None);
            context.EnableConcurrentExecution();
            context.RegisterCompilationStartAction(Start);
        }

        private static void Start(CompilationStartAnalysisContext context)
        {
            if (!context.Options.AnalyzerConfigOptionsProvider.GlobalOptions.TryGetValue(AotProperty, out var isAot)
                || !string.Equals(isAot, "true", StringComparison.OrdinalIgnoreCase))
            {
                return;
            }

            var known = new HashSet<ITypeSymbol>(SymbolEqualityComparer.Default);
            Collect(context.Compilation.Assembly.GlobalNamespace, known);

            context.RegisterOperationAction(x => Analyze(x, known), OperationKind.Invocation);
        }

        private static void Analyze(OperationAnalysisContext context, HashSet<ITypeSymbol> known)
        {
            var call = (IInvocationOperation)context.Operation;
            var owner = call.TargetMethod.ContainingType?.ToDisplayString();

            if (owner is "Microsoft.AspNetCore.Http.TypedResults" or "Microsoft.AspNetCore.Http.Results")
            {
                AnalyzeAnswer(context, call, known);
            }
            else if (owner == EndpointsName)
            {
                AnalyzeHandler(context, call, known);
            }
        }

        // Ok(value), Created(uri, value), Json(value)
        private static void AnalyzeAnswer(OperationAnalysisContext context, IInvocationOperation call, HashSet<ITypeSymbol> known)
        {
            if (call.TargetMethod.Parameters.Any(x => Is(x.Type, TypeInfoName) || Is(x.Type, ContextName)))
            {
                return;
            }

            foreach (var argument in call.Arguments)
            {
                var declared = argument.Parameter?.OriginalDefinition.Type;

                // the value is a type parameter (TypedResults) or an object (Results)
                if (argument.ArgumentKind == ArgumentKind.Explicit
                    && (declared?.TypeKind == TypeKind.TypeParameter || declared?.SpecialType == SpecialType.System_Object))
                {
                    Check(context, known, GetValueType(argument.Value), argument.Syntax.GetLocation());
                }
            }
        }

        // MapGet("/address", handler)
        private static void AnalyzeHandler(OperationAnalysisContext context, IInvocationOperation call, HashSet<ITypeSymbol> known)
        {
            foreach (var argument in call.Arguments)
            {
                var handler = FindHandler(argument.Value);

                if (handler == null)
                {
                    continue;
                }

                var answer = Unwrap(handler.ReturnType);

                // a text goes out as it is, and a result writes itself (AnalyzeAnswer)
                if (answer != null && answer.SpecialType is not (SpecialType.System_Void or SpecialType.System_String)
                    && !Is(answer, ResultName) && !answer.AllInterfaces.Any(x => Is(x, ResultName)))
                {
                    Check(context, known, answer, argument.Syntax.GetLocation());
                }

                foreach (var parameter in handler.Parameters)
                {
                    if (parameter.GetAttributes().Any(x => Is(x.AttributeClass, FromBodyName)))
                    {
                        Check(context, known, parameter.Type, argument.Syntax.GetLocation());
                    }
                }
            }
        }

        private static void Check(OperationAnalysisContext context, HashSet<ITypeSymbol> known, ITypeSymbol? type, Location location)
        {
            if (type != null && !IsFromFramework(type) && !known.Contains(type.WithNullableAnnotation(NullableAnnotation.None)))
            {
                context.ReportDiagnostic(Diagnostic.Create(Rule, location, type.ToDisplayString()));
            }
        }

        // AddProblemDetails brings the description of these.
        private static bool IsFromFramework(ITypeSymbol type)
        {
            return type.ToDisplayString() is "Microsoft.AspNetCore.Mvc.ProblemDetails" or "Microsoft.AspNetCore.Http.HttpValidationProblemDetails";
        }

        private static ITypeSymbol? GetValueType(IOperation value)
        {
            while (value is IConversionOperation { IsImplicit: true } conversion)
            {
                value = conversion.Operand;
            }

            return value.Type;
        }

        private static IMethodSymbol? FindHandler(IOperation value)
        {
            while (value is IConversionOperation conversion)
            {
                value = conversion.Operand;
            }

            return value is not IDelegateCreationOperation handler
                ? null
                : handler.Target switch
                {
                    IMethodReferenceOperation reference => reference.Method,
                    IAnonymousFunctionOperation function => function.Symbol,
                    _ => null,
                };
        }

        // Task<T> and ValueTask<T> give T. Task and ValueTask give no answer: null.
        private static ITypeSymbol? Unwrap(ITypeSymbol type)
        {
            if (type is INamedTypeSymbol { Name: "Task" or "ValueTask" } task && task.ContainingNamespace.ToDisplayString() == "System.Threading.Tasks")
            {
                return task.IsGenericType ? task.TypeArguments[0] : null;
            }

            return type;
        }

        private static bool Is(ITypeSymbol? type, string name)
        {
            for (var current = type; current != null; current = current.BaseType)
            {
                if (current.OriginalDefinition.ToDisplayString().Split('<')[0] == name)
                {
                    return true;
                }
            }

            return false;
        }

        private static void Collect(INamespaceOrTypeSymbol container, HashSet<ITypeSymbol> known)
        {
            foreach (var member in container.GetMembers())
            {
                if (member is INamespaceSymbol child)
                {
                    Collect(child, known);
                }
                else if (member is INamedTypeSymbol type)
                {
                    if (Is(type, ContextName))
                    {
                        known.UnionWith(type.GetAttributes()
                            .Where(x => Is(x.AttributeClass, SerializableName) && x.ConstructorArguments.Length > 0)
                            .Select(x => x.ConstructorArguments[0].Value).OfType<ITypeSymbol>());
                    }

                    Collect(type, known);
                }
            }
        }
    }
}
