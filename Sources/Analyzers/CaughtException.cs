// Copyright (c) 2026 DevOnBike.
// This file is part of DevonBike Overfit.
// DevonBike Overfit is licensed under the GNU AGPLv3.
// For commercial licensing options, contact: devonbike@gmail.com

using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Operations;

namespace DevOnBike.Overfit.Analyzers
{
    /// <summary>What a catch block does with the exception that it caught. Used by OVERFIT050 and OVERFIT0xx-notported.</summary>
    internal static class CaughtException
    {
        /// <summary>The block has a <c>throw;</c>.</summary>
        public static bool IsRethrown(ICatchClauseOperation clause)
        {
            return clause.Handler.Descendants().OfType<IThrowOperation>().Any(x => x.Exception == null);
        }

        /// <summary>
        /// The block gives the whole exception to a call, to a new exception or to a variable. A read of one member
        /// (<c>exception.Message</c>) and a check of the type do not count, because the stack trace and the inner
        /// exceptions are gone after them.
        /// </summary>
        public static bool IsHandedOn(ICatchClauseOperation clause)
        {
            return clause.ExceptionDeclarationOrExpression is IVariableDeclaratorOperation declarator
                && clause.Handler.Descendants()
                    .OfType<ILocalReferenceOperation>()
                    .Any(x => SymbolEqualityComparer.Default.Equals(x.Local, declarator.Symbol) && IsWhole(x));
        }

        private static bool IsWhole(IOperation reference)
        {
            var parent = reference.Parent;

            while (parent is IConversionOperation)
            {
                parent = parent.Parent;
            }

            return parent switch
            {
                IIsPatternOperation or IIsTypeOperation => false,
                IMemberReferenceOperation => false,
                // exception.ToString() has the stack trace and the inner exceptions
                IInvocationOperation invocation => invocation.TargetMethod.Name == "ToString",
                _ => true
            };
        }
    }
}
