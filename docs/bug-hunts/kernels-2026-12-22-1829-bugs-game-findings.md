# Bug hunt: Sources/Main/Kernels and Sources/Main/Intrinsics

- Scope: `Sources/Main/Kernels/` (7 .cs files), `Sources/Main/Intrinsics/` (2 .cs files)
- UTC: 2026-12-22-1829. Commit: a3694c0
- Score: 4 points, 2 defects
- Run ended: by scope (inside the ten-minute cap)
- README.md: both directories have one. I read both.
- No build, test or benchmark ran. All findings come from reading the code.

## 1. Stale packed conv kernels after a weight load (wrong number)

- What breaks: after `Eval()`, a load of new weights keeps the old MR-major kernel pack. Inference then uses the OLD kernels with the NEW bias.
- Where: `Sources/Main/DeepLearning/ConvLayer.cs` `LoadParameters` (both overloads), `Load(BinaryReader)`; `PrepareInference` returns early when `_kernelsPacked != null`. `Sequential.Load` sets `_inferencePrepared = false` but does not release the pack. The consumer is `Conv2DGemmKernels.GemmFusedIm2Col` (`suppliedPack`).
- Trigger: AVX-512F CPU, default env; `model.Eval(); ... model.Load(path);` then `ForwardInference`. Any conv layer with `UsePackedA`, not (inC=1, k=3), and not the 1x1/pad0/stride1 shape. On AVX2 the pack is not read, so the output is correct there: the result differs by CPU.
- How anyone notices today: they do not. No exception. `LinearLayer.LoadParameters` invalidates its cache; `ConvLayer` does not.
- Test that catches it: on AVX-512, Eval, run, load different kernels, run, compare with a fresh layer that has the same weights.
- Related: a weight update (optimizer, direct `DataSpan` write) after `Eval()` without `Train()` or `InvalidateParameterCaches()` has the same effect. That needs a caller to skip the call.

## 2. MaxPool winner indices are stored as float (wrong gradient, possible crash)

- What breaks: a float holds integers exactly only up to 2^24 = 16,777,216. The index is `batchOffset + position`, so larger indices round to a neighbour element.
- Where: `Sources/Main/Kernels/PoolingKernels.cs` `MaxPool2DForwardWithIndicesPool2Scalar`, `...Pool2Avx2` (`ConvertToVector256Single`), `...Generic`; reader `Sources/Main/Ops/TensorMath.Pooling.cs` `MaxPool2DBackward` (`(int)idxS[i]`).
- Trigger: training with `batch * C * H * W > 16,777,216` at a MaxPool input (example: batch 32, 64 x 112 x 112 = 25,690,112). All CPUs.
- Result: the gradient goes to the wrong input element. An odd last index can round up to the span length and throw `IndexOutOfRangeException`.
- How anyone notices today: only as worse training. They do not otherwise.
- Test that catches it: call the kernel with `batchOffset: 1 << 24` and an odd winner position; assert the exact index.

## Observed, not scored

- NaN handling differs by path (NaN input only). `MaxPool2DForwardNchw` pool=2: `a > b ? a : b` drops or keeps NaN by column position. The generic path ignores NaN. `ActivationKernels.Relu` (TensorPrimitives.Max) is documented by .NET to propagate NaN, but `ElementwiseKernels.ReLU` and `Simd.Relu` return 0. I did not run this.

## Coverage

Reviewed and found clean (tails, remainders, ISA gates): `Simd.cs`, `CpuFeatures` use, `ElementwiseKernels`, `LinearKernels` (all forward and backward paths), `Conv2DKernels`, `Conv2DGemmKernels` (gather, pack, micro-kernels, partial tiles, M-split), average and global pooling.

Not reached: `Conv2DWinogradKernels` (I saw no caller in `Sources/Main`; I did not read the body). `CpuFeatures.cs` body (I read its members from a grep only). Callers outside the two directories, except `ConvLayer`, `Sequential.Load` and MaxPool in `TensorMath.Pooling.cs`.

The score is below 21 and the run ended by scope. The read kernels have correct tail and remainder handling as far as reading shows.
