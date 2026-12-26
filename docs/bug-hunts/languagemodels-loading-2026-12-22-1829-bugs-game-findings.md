# Bug hunt: Sources/Main/LanguageModels/Loading

- UTC: 2026-12-22 18:29. Commit: a3694c0. README present and read.
- Score: 12 points, 6 defects. Five are below. One is withheld from this file and was sent to the lead directly.
- Ended by scope for the loader paths; stopped before the 10-minute cap. Some files were not read (see Coverage).
- Nothing was built or run. "Confirmed" means confirmed by code, plus a header parse of local GGUF files where stated.

## 1. GGUF llama3 RoPE scaling is dropped (rope_freqs.weight is never read)
- What breaks: Llama 3.x GGUF runs with unscaled RoPE, so low-frequency pairs rotate up to 32x too fast. No error.
- Where: `GgufLlamaLoader.LoadFromReader`, GPT1Config construction (no `RopeScaling`, `RopeFreqFactors` only for phi3).
- Evidence: `C:\llama\Llama-3.2-3B-Instruct-Q4_K_M.gguf` holds `rope_freqs.weight` [64], values 1.0 rising to 32.0, freq_base 500000. Same tensor present in `C:\orpheus\orpheus-3b-0.1-ft-q4_k_m.gguf`. `grep rope_freqs Sources` returns nothing.
- Notice today: no. Text stays fluent. The safetensors path does apply the scaling (`LlamaConfigReader`), so the two paths disagree.
- Test: GGUF-vs-safetensors logit parity for Llama 3.2 at a position above 100; or assert the engine RopeTable reflects `rope_freqs.weight`.
- Not measured: size of the output error.

## 2. Qwen3 safetensors loads without QK-RMSNorm
- What breaks: `q_norm` / `k_norm` are never read and `UsesQkNorm` is never set.
- Where: `SafetensorsLlamaLoader.Load(ISafetensorsSource, ...)`, `LlamaConfigReader.Parse` (`model_type` not read).
- Trigger: a Qwen3 config where head_dim * heads == hidden_size (4B 2560/20/128, 8B 4096/32/128, 32B; dims from model knowledge, not checked against a file). 0.6B throws the head_dim error instead.
- Callers: `OverfitClient`, `HuggingFaceChatModel`, `QwenChatModel`.
- Notice today: no.
- Test: tiny synthetic Qwen3 safetensors with `q_norm.weight`; assert it is applied or the load throws.

## 3. No architecture allow-list: unsupported archs load as generic Llama
- What breaks: any GGUF with Llama-style tensor names loads; unknown `general.architecture` gets SwiGLU, adjacent RoPE, no extra norms.
- Where: `GgufLlamaLoader.LoadFromReader` (`arch` is used only for feature flags). Same for safetensors, which ignores `model_type`.
- Trigger: Gemma 1 (`gemma`) or Gemma 3 (`gemma3`) with explicit `key_length` 256; Gemma embedding scale and extra norms are skipped. `docs/supported-models.md:60-61` lists these as not loading. Not verified with a Gemma 1/3 file.
- Notice today: only by reading the output.
- Test: GGUF with `general.architecture=gemma3` must throw.

## 4. A stale .repack sidecar silently replaces the model's weights
- What breaks: the sidecar is matched by tensor name and shape only. It carries no hash, length or timestamp of its source GGUF.
- Where: `RepackedWeightsFile.Open` / `BuildFromGguf`; `GgufLlamaLoader.AttachPrepacked`; `TryOpenSidecar`.
- Trigger: build `model.gguf.repack`, then replace `model.gguf` with another fine-tune of the same architecture at the same path. FFN and whole-attention kernels use the OLD weights; the embedding and other tensors use the new ones.
- Notice today: no.
- Test: build a sidecar from model A, load model B with it, assert the sidecar is rejected.

## 5. rope.dimension_count is ignored (partial RoPE)
- What breaks: the whole head dimension is rotated even when the file says to rotate only part of it. For phi3 the short `rope_factors_short.weight` also under-fills the `headDim/2` array, leaving zeros.
- Where: `GgufLlamaLoader.LoadFromReader`; `LoadF32Vector`.
- Trigger: `{arch}.rope.dimension_count` < head_dim. Phi-4-mini-instruct (partial_rotary_factor 0.75) is the expected case, from model knowledge; no such file on this box. Local Phi-3.5 and Phi-4 14B load correctly as far as checked.
- Notice today: no.
- Test: assert the load throws, or rotates partially, when dimension_count != head_dim.

## Unscored, unverified
- `LlamaConfigReader.Parse` reads only top-level `rope_theta` / `rope_scaling`. A `rope_parameters` object (the newer transformers layout, as I recall it) would be skipped, giving theta 10000. No file checked.
- `SafetensorsLlamaLoader` drops `o_proj.bias` and MLP biases without a message. Not checked against a config with `attention_bias` / `mlp_bias` true.

## Shared root cause
1, 2, 3 and 5: the loaders read the metadata they know and ignore the rest. Nothing rejects an unconsumed tensor or an unhandled architecture. A "every tensor in the file was consumed" check would have caught 1 and 2.

## Coverage
Reviewed, nothing found: `GgufReader` (apart from the withheld item), `GgufTensorInfo`, `GgmlDequant` (Q4_K scale unpacking matched from memory of llama.cpp), `SequentialChunkReadStream`, `SafetensorsReader` header checks and F32/F16/BF16 reads, `ShardedSafetensorsReader`, `SafetensorsSource`, `SafetensorsGpt2Loader` weight mapping, `MemoryMappedModelFile.Slice`, `HuggingFaceChatTemplate` (skimmed).

Not reached or only partly read: `GgmlQuant`, `GgmlType`, `GgufFormat`, `GgufValueType`, `ISafetensorsSource`, `SafetensorsDType`, `SafetensorsTensorInfo`, the first lines of `SafetensorsReader` and `MemoryMappedModelFile`, parts of the `GgufLlamaLoader` helper block (approx. lines 1020-1068).
