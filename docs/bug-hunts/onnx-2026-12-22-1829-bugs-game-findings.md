# Bug hunt: Sources/Main/Onnx (numerical correctness)

- UTC: 2026-12-22-1829. Commit: a3694c0. Ended by scope (approximately 2 minutes used). README read.
- This file lists 5 silent wrong-answer defects. It does not list parser-robustness items; those went to the team lead.
- Method: static reading only. No build and no test ran.

## Findings, ranked by damage

### 1. A 4-D BatchNormalization normalizes with the wrong channel
- What breaks: `BatchNormOperator` always builds `BatchNorm1D(C)`. `BatchNorm1D.ForwardInference` cuts the input into slices of C elements, so element k gets channel k % C. In NCHW the channel is k / (H*W). The result is wrong when H*W > 1 and C > 1.
- Where: `Operators/BatchNormOperator.cs` `Build` (no rank check); `DeepLearning/BatchNorm1D.cs` `ForwardInference`.
- Notice today: none. C divides C*H*W, so nothing throws. I found no test in `Tests` that contains "BatchNormalization".
- Test: Conv then BatchNormalization with C=2, H=W=2 and different scale per channel; compare with ONNX Runtime.

### 2. The linear importer drops an Add of a constant
- What breaks: for `Add(x, initializer)`, `AddOperator` returns `OnnxAddLayer`. In a `Sequential`, its one-input `ForwardInference` only copies the input. The constant has no effect.
- Where: `Operators/AddOperator.cs` `Build`; `DeepLearning/OnnxAddLayer.cs` `ForwardInference(input, output)`. `ValidateLinearTopology` accepts the graph.
- Notice today: none. The graph importer throws for the same graph.
- Test: `OnnxImporter` on Gemm then Add(constant).

### 3. Conv ignores auto_pad; MaxPool ignores auto_pad and dilations
- What breaks: `auto_pad=SAME_UPPER/SAME_LOWER` becomes padding 0. MaxPool dilations become 1. `AveragePoolOperator` rejects both attributes; these two do not.
- Where: `Operators/ConvOperator.cs` `Build`; `Operators/MaxPoolOperator.cs` `Build`.
- Notice today: a later shape mismatch can throw. A global pool hides the smaller map, and then nothing reports it.
- Test: import a SAME_UPPER Conv then GlobalAveragePool; compare values.

### 4. Conv and AveragePool apply the height padding to the width
- What breaks: pads [1,0,1,0] pass the symmetry check (top=bottom, left=right). The code then uses pads[0] for both axes.
- Where: `ConvOperator.Build`, `AveragePoolOperator.Build`. The graph is valid ONNX; MaxPool rejects it.
- Notice today: none if a global pool follows.
- Test: 3x3 Conv with pads [1,0,1,0]; assert a throw or the correct shape.

### 5. Softmax on rank 3 or 4 normalizes over the whole tensor
- What breaks: `SoftmaxOperator` accepts axis=-1 for any rank. `SoftmaxActivation.ForwardInference` runs one softmax over the full span. Opset 13 requires one softmax per last-dimension row.
- Where: `Operators/SoftmaxOperator.cs` `Build`; `DeepLearning/SoftmaxActivation.cs`.
- Notice today: none.
- Test: input [1,2,2,2], axis=-1; each pair must sum to 1.

## Earlier findings that are still open (not scored)
From onnx-2026-08-02-0725: #1 (`graph.output` is never read), #4 (Flatten axis ignored), #5 (Add shapes not compared at load).

## Coverage
Reviewed: ProtoReader, OnnxProtoParser, OnnxExternalData, both importers, OnnxGraphModel, OnnxGraphNode, all operator files, OnnxTensor, OnnxAttribute, two schema enums.
Not reached: the other Schema DTOs, OnnxShapeContext, WireType; the layer internals of MaxPool2D, AveragePool2D, GlobalAveragePool2D and the Conv kernels.
Found clean: GemmOperator weight transpose, FuseConvRelu reader count, the external-data path and range checks.

Score: the run found 8 defects (16 of 21 points); 5 are listed here. The run ended by scope.
