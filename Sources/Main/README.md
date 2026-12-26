# Sources/Main

`DevOnBike.Overfit` — the engine. Pure C#, no native binaries, no Python runtime, no ONNX Runtime
dependency. The identity of this assembly is zero-allocation, Native-AOT-compatible CPU inference.

## Runtime areas

The table was rebuilt against the tree on 2026-12-26. Before that it named seven directories out of
thirty and never mentioned `LanguageModels`, which is the largest area here by a factor of four. File
counts are given because they tell you where the mass is.

### Language models

```text
LanguageModels     220  GGUF/safetensors loading, decode runtime, chat, tools, retrieval, Whisper
```

The sub-areas, since one directory of 220 files is not navigable:

```text
  Runtime           55  KV-cache decode, per-token kernels, quantized dot products
  Loading           21  GGUF and safetensors readers, per-architecture loaders
  Skills            19  Prompt-level skills and their optimizer
  Retrieval         18  RAG — chunking, index, query
  Contracts         14  The interfaces the runtime is written against
  LoRA              13  Adapter load/save, QLoRA fine-tuning
  Agents            12  ReAct tool-use loop
  Constraints       12  Grammar and JSON-schema constrained decoding
  Whisper           10  Speech-to-text encoder/decoder
  Chat               8  Templates, sessions, message formatting
  Tokenizers         7  BPE families per model architecture
  Embeddings         6  Sentence-embedding encoders
  Tools              5  Tool-call plumbing
  Quantization       5  Contracts only — the decode kernels live in Runtime
  Sampling           4  Temperature, top-k/top-p, Mirostat
  Memory             3  Conversation memory
  Rope               3  Rotary position embedding tables and kernels
  Evolutionary       2  Prompt search
  Experimental       1
```

### Neural network core

```text
DeepLearning       45  Layers, Sequential, train/eval state, save/load
Onnx               33  Hand-rolled ONNX import — two importers, see below
Ops                24  TensorMath — graph-aware training math
Autograd           16  Reverse-mode tape, ownership model, checkpointing
Tensors            13  Tensor storage, views, PooledBuffer
Kernels             7  The SIMD leaf kernels: Linear, Conv2D, Pooling, Activation, Elementwise
Inference           6  Prepared zero-allocation inference facade
Optimizers          4  Adam (AdamW by default), SGD, LRScheduler
Intrinsics          2  CpuFeatures and the Simd helpers used by Ops and Autograd
Maths               2  ArgMax, partial sort, the seeded RNG for weight init
Parameters          1  Parameter — the trainable-tensor type optimizers consume
```

### Audio

```text
Audio              53  WAV/MP3 decode, resampling, mel spectrogram, TTS (Orpheus + Snac codec)
```

### Classical machine learning and search

```text
Data               36  Feature preparation pipeline, normalizers, selection layers, serialization
Evolutionary       29  Population-based gradient-free optimization, MAP-Elites, CMA-ES
Statistics         27  Distribution-free rank statistics for anomaly detection
Training           16  Training engine, data-parallel trainer, learning-rate schedules
Statistical         7  A Gaussian HMM, a SHAP sampler and a sliding window. Three unrelated groups
Trees               3  Read-only XGBoost predictor — pure-managed GBDT inference
Tokenization        3  The generic BPE/character tokenizers, separate from the LM ones
```

### Infrastructure

```text
Runtime             9  OverfitParallel, ContainedPath, clocks, GC scopes, disposal helpers
Diagnostics         8  ValueStopwatch, telemetry, throughput, the hot-path attribute
Serving             4  Resource pool and load reporting for a hosted engine
Exceptions          3  OverfitException and its format/runtime subclasses
Licensing           2  Licence mode and the startup notice
Text                1  ValueStringBuilder — internal, so this area has no public surface
Core                1  One legacy extension method with no caller in the repository
Properties          1  AssemblyInfo
```

`Statistical` and `Core` are named here as they are, not as they should be. Both are flagged for
removal or redistribution; see the review notes under `docs/`. A reader who finds them should not
assume they are load-bearing.

## Two execution paths, and mixing them is the common mistake

This is the first thing to understand about this assembly.

- **Inference** — `InferenceEngine` with caller-owned buffers, zero allocations per call, through
  `IInferenceBackend` to `SequentialInferenceBackend` or `OnnxGraphInferenceBackend`. There is no
  `AutogradNode` and no `ComputationGraph` on this path. Layers call `Kernels.*` directly.
- **Training** — `ComputationGraph` records a tape of `AutogradNode`s, then `graph.Backward(loss)`
  walks it and `graph.Reset()` reclaims temporaries by ownership tag. Operations that record tape
  live on the graph facade.

The two have different allocation policies. A change that is correct on one path can be wrong on the
other.

## Inference path

The preferred production API is:

```csharp
engine.Run(input, output);
```

The hot path must avoid:

```text
model.Forward(...)
AutogradNode
ComputationGraph
new arrays per call
ToArray()
LINQ in runtime code
```

`InferenceEngine.Run(...)` uses caller-owned input and output buffers plus prepared reusable internal
buffers.

**One sharp edge, worth knowing before you size a buffer.** `Run` rejects an output span that is too
small and accepts one that is larger than required. A larger span is passed to the last module
unsliced. Four places in this assembly used to use such a span whole, and they were fixed on
2026-12-26. Be precise about what each one did, because the severities differ. `TensorMath.StableSoftmax`
and `BoostedTreeModel.Predict` summed the stale tail into a denominator and **returned wrong numbers**;
the first was live through `InferenceEngine.Run`. `ResidualBlock.ForwardInference` and a private helper
in `Data/Normalizers/Log1pNormalizer` returned correct values and only overwrote memory past their own
output. Three of the four now carry a test; the normalizer does not, because both of its call sites pass
an exactly-sized span and the method is private, so no test can reach the fault.

If you write a new module, write exactly `input.Length` elements of the destination and leave the rest
alone. The idiom to copy is `GgufReader`, which slices every destination before handing it to a reader.

## Language-model runtime

```csharp
using var engine = CachedSlmInferenceEngine.FromGpt1(model);
```

Weights are never copied at session creation. The layering is:

```text
CachedSlmInferenceEngine   public entry; FromGpt1(model) wires the adapter
  CachedSlmSession         per-session state: KV buffers plus a position counter
    StackWeights           BlockWeights[] plus final norm plus LM head
    KeyValueCache          pre-allocated K/V, O(N) decode
```

`CachedLlamaInferenceEngine` and `CachedLlamaSession` are the Llama-family counterparts, and
`ChatSession` sits above either one. All weight handles are `ReadOnlySpan<float>` taken from
`TensorStorage` at decode time. Session creation allocates the KV buffers; per-token decode is
designed to allocate nothing.

**That last sentence is a design intent, not a measurement reported here.** The repository does assert it
with `GetAllocatedBytesForCurrentThread` in a number of tests, but every such test that exercises a real
model path is marked `[LongFact]` or needs a local model fixture, so a clean CI checkout does not check
it. Treat "0 B per token" as a claim to re-measure, not as a guarantee this file verified.

Model loading is one-directional: an external format is read into an Overfit model, and nothing is
written back out. `GgmlType` recognises fifteen GGML type codes.

## ONNX import

Hand-rolled protobuf parsing, no `Google.Protobuf` dependency. Import only — there is no exporter.
External `.data` sidecar files are resolved automatically. An unsupported operator throws
`OverfitRuntimeException` naming the operator.

**There are two importers, and the older half of this section claimed there was one.** Pick by
topology:

```text
OnnxImporter.Load(path)                           linear topology -> Sequential
OnnxGraphImporter.Load(path, inputSize, outputSize)  DAG -> OnnxGraphModel
```

Wrap the graph model in `OnnxGraphInferenceBackend`, then `InferenceEngine.FromBackend(backend)`.
The graph importer exists specifically for skip connections, so the constraint "linear topology only"
that stood here until 2026-12-26 was false for the assembly as a whole.

Operators the mapper dispatches, read from `OnnxOperatorMapper` rather than from memory:

```text
Gemm  Conv  Add
Relu  Tanh  Sigmoid  Softmax
MaxPool  AveragePool  GlobalAveragePool  ReduceMean
Reshape  Flatten
BatchNormalization
Identity  Dropout          (eval-mode no-ops)
```

The exception message in `OnnxOperatorMapper` lists fewer than the switch above it dispatches. Trust
this table or the code, not that message.

Constraints that still hold at import:

```text
FP32 only
NCHW layout
Concrete shapes required
No quantized or FP16 tensors
Conv with group != 1 is refused, so grouped and depthwise ONNX convolutions do not load
Concat is absent, so an architecture that joins by concatenation does not load
```

The depthwise constraint is about the importer, not the library: `DepthwiseConv2DLayer` exists and
works, but no ONNX path reaches it.

Example:

```csharp
using DevOnBike.Overfit.Onnx;
using DevOnBike.Overfit.Inference;

var model = OnnxImporter.Load("mnist_cnn.onnx");
model.Eval();

using var engine = InferenceEngine.FromSequential(
    model,
    inputSize: 1 * 28 * 28,
    outputSize: 10);

var input = new float[1 * 28 * 28];
var output = new float[10];

engine.Run(input, output);
```

## Main-project coding rules

Runtime code in `Sources/Main` stays conservative. Two analyzer layers enforce the first group at
every build, not just at publish:

- No LINQ, no `System.Reflection`, no `Expression`, no `Activator`, no `Array.Copy`, and no raw
  `ArrayPool<T>.Shared` — use `Span<T>.CopyTo` and `PooledBuffer<T>`. Banned by name in
  `BannedSymbols.txt` with `RS0030` set to error.
- No jagged `float[][]` (`OVERFIT033`) and one top-level type per file (`OVERFIT034`).
- `System.Diagnostics.Stopwatch` is banned here; use the allocation-free `ValueStopwatch`.

And by convention:

- Prefer explicit loops over spans.
- Avoid hidden allocations; keep import-time allocation out of inference hot paths.
- Keep the training and inference allocation policies separate.
- Do not add a dependency without a clear architectural reason.

`Tests/AotSmokeTest` is the real AOT consumer: a library cannot be Native-AOT compiled directly, so the
smoketest publishes under `PublishAot=true` and promotes IL2026 / IL3050 / IL31xx on reachable code to
errors.

## Benchmark status

These figures are carried over unchanged from the previous version of this file. They were not
re-measured on 2026-12-26 and no claim is made here about whether they still hold.

```text
Linear(784,10): ~250-300 ns/op, 0 B
Linear(4096,10): ~1.08 us, 0 B
MLP 784->256->128->10: ~10-12 us, 0 B
Small CNN: ~5-6.5 us, 0 B
Imported ONNX MNIST CNN: ~7.5 us, 0 B
```

See `Sources/Benchmark/README.md` and `docs/InferenceBenchmarkSummary.md` for the full tables, and
`docs/performance-discipline.md` before trusting or producing any number of this kind.
