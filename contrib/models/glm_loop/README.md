# Contrib Model: GLM-5.4 (`GlmLoopForConditionalGeneration`)

Reference checkpoint: [`zai-org/GLM-5.4`](https://huggingface.co/zai-org/GLM-5.4)
(`model_type: glm_loop`, `transformers_version: 5.28.0`). A 754B-parameter
MXFP8 mixture-of-experts multimodal model with ~32B active parameters and a
weight-shared looped middle decoder.

> **Status: P0 + P1 + P2 CPU end-to-end tiny model + P3 rank-local MXFP8
> sharding / vLLM Neuron model / full-checkpoint trn2 smoke + P4 DSA indexer
> long-context path + P4 >2048 device smoke PASS (2026-12-30) + M1 chunked
> indexer / gathered sparse attention (CPU parity, 2026-12-30).** This folder provides the
> config parser, loop layout, HF `AutoConfig` + vLLM `ModelRegistry`
> registration, the weight index reader/expected-weight plan, the MXFP8/BF16
> dequantization loader, CPU parity implementations of MLA attention + DSA
> indexer, dense and 256-expert MoE layers, the full looped decoder forward
> (prelude → loop × cycles with damp gates and repeated latent KV banks → coda →
> norm → LM head), the TP/EP rank-local sharding plan with MXFP8 scale alignment
> (12.78 GiB MXFP8 weights per rank at TP64/EP64 on trn2), and the P3
> vLLM Neuron model (`neuron_model.py`) with paged 106-slot latent-KV caches,
> loop-cycle repeat attention, dequantizing safetensor loaders, and the P4 DSA
> Lightning indexer with sparse top-2048 long-context masks (paged indexer key
> cache per full layer, shared/loop carry semantics, chunked prefill and decode).
> The tiny-model logits match an independent brute-force reference, including a
> long-context T=11 > index_topk=8 case, chunked prefill and paged decode. The
> full 754B checkpoint smoke passed on one `trn2.48xlarge` at `max_model_len=512`
> (P3) and at `max_model_len=2304` with a 2100-token prompt through the DSA indexer
> (P4, 2026-12-30); M1 replaces the dense context-wide score/mask tensors with a
> chunked top-k indexer and per-token gathered sparse attention (CPU parity).
> Native MXFP8/FP8 kernels, FP8 KV/offload, concurrency/prefix caching, MTP,
> accuracy/GSM8K and vision remain.

## Architecture (from the released config.json)

| Item | Value |
|---|---|
| Registry name | `GlmLoopForConditionalGeneration` |
| Decoder physical layers | 78 (`layer_types`: `indexed_attention` × 78) |
| Looped decoder | 26 prelude + 28 loop × 2 cycles + 24 coda = **106 effective slots** |
| Loop gate | 2 `loop_region_gate_1_{0,1}` (`weight [1, 6144]`, `bias [1]`); sigmoid damped blend `hidden = entry + β·(loop_out − entry)` per cycle |
| Loop repeat attention | second cycle uses a 128-token local window (`loop_swa_window`) |
| Hidden / vocab | 6144 / 154880 (untied LM head) |
| Attention | MLA: `q_lora_rank` 2048, `kv_lora_rank` 512, 64 Q / 64 KV heads, `qk_nope` 192, `qk_rope` 64, `v` 256 |
| Sparse attention | DSA / Lightning indexer: 32 index heads, `index_head_dim` 128, `index_topk` 2048, 21 `full` indexer layers + 57 `shared` layers |
| Position | interleaved MRoPE (`mrope_section` [8, 12, 12], `rope_theta` 8,000,000, 1M context) |
| MoE | 3 dense layers + 75 sparse layers; 256 routed experts top-8 + 1 shared, `moe_intermediate_size` 2048, sigmoid + `noaux_tc` router, `routed_scaling_factor` 2.5 |
| Vision (P4) | 24-layer ViT, hidden 1024, patch 14, image 448, spatial merge 2, projector to 6144 |
| MTP (deferred) | 1 extra layer at index 78 (MoE + indexer + `eh_proj`/`enorm`/`hnorm`/`shared_head.norm`) |
| Quantization | MXFP8: `F8_E4M3` linears + `U8` `*_scale_inv` per `[1, 32]` block; norms/embed/lm_head/router/indexer `k_norm`/`weights_proj` stay BF16, router correction bias FP32 |

## Loop layout (`GlmLoopLayout`)

`slot_to_physical` maps each executed slot to its checkpoint layer:

| Effective slots | Physical layers |
|---|---|
| `0..25` | `0..25` (prelude) |
| `26..53` | `26..53` (loop, cycle 0) |
| `54..81` | `26..53` (loop, cycle 1 — same weights) |
| `82..105` | `54..77` (coda) |

The DSA top-K anchors follow the same rule: `full` layers compute their own
top-K; `shared` layers reuse the last anchor; second-cycle loop slots reuse the
first-pass anchor of their physical layer. For GLM-5.4 this yields 21 top-K
computations over 106 slots (`index_topk_pattern`).

## Weight index and plan (`weight_index.py`)

The released checkpoint has 282 safetensors shards and 118,980 tensors:

| Group | Tensors |
|---|---:|
| Main text decoder (`model.language_model.layers.0..77`, embed, norm, lm_head, loop gates) | **117,064** |
| MTP layer 78 (`*.layers.78.*`, ignored in P0) | 1,569 |
| Vision (`model.visual.*`, ignored in P0) | 347 |

`expected_weight_specs(config)` derives all 117,064 main-decoder names and
shapes from the config alone (including the 58,266 `*_scale_inv` tensors for
MXFP8). `WeightIndex.from_pretrained` reads `model.safetensors.index.json` or
safetensors headers without loading tensor data, and `plan_report` compares a
checkpoint index with the plan (ignoring `model.visual.*` and the MTP layer for
the text-only P0 scope). Validated against the released checkpoint index on
2026-12-25: 117,064/117,064 planned tensors matched with zero unexpected
main-decoder keys.

The released loop gates (`loop_region_gate_1_{cycle}.{weight,bias}`) map to
the HF-5.28 native names `model.language_model.loop_damp_gates.{cycle}.*`
(`native_parameter_name`).

## Files

| File | Purpose |
|---|---|
| `src/__init__.py` | vLLM general-plugin `register()`: registers `AutoConfig` types, `GlmLoopForConditionalGeneration` in `ModelRegistry`, and adds it to `vllm_neuron.model.registry.get_models()` |
| `src/config.py` | HF config classes (`GlmLoopHFConfig`, `GlmLoopTextHFConfig`, `GlmLoopVisionHFConfig`), `GlmLoopLayout`, `GlmLoopTextConfig`, `GlmLoopConfig` validation/parsing |
| `src/weight_index.py` | `WeightIndex`, `read_safetensors_header`, `expected_weight_specs`, `quantization_name`, `native_parameter_name` |
| `src/factory.py` | `GlmLoopForConditionalGeneration` factory, `validate`, TP-size validation |
| `src/model.py` | Full P2 CPU model: embeddings, looped decoder execution + damp gates, saved first-cycle latent banks, final norm + LM head, checkpoint name loading |
| `src/moe.py` | `GlmLoopMLP` (SwiGLU), `GlmLoopMoE` (256 routed experts top-8, noaux_tc float32 router, shared expert) |
| `src/decoder.py` | `GlmLoopDecoderLayer`: pre-norm attention + dense MLP/MoE residual block |
| `src/parallel.py` | `GlmLoopParallelPlan`: TP/EP sharding validation and per-rank dims (e.g. TP64/EP64 → 1 head, 4 experts/rank) |
| `src/sharding.py` | P3 rank-local weight specs: row/col TP slices (heads, dense/shared MLP, vocab), EP expert ownership, MXFP8 scale block alignment, `slice_tensor`, per-rank byte accounting |
| `src/neuron_weights.py` | P3 MXFP8 dequantizing `SafetensorsWeightLoader` transforms (`read_dequantized`, `dequant_loader`, `stacked_dequant_loader`, `qkv_a_loader`, `plain_loader`); accept tensors or safetensor slices |
| `src/neuron_model.py` | P3/P4 vLLM Neuron model: 106-slot paged latent-KV caches, column-sharded low-rank `qkv_a`/head-sharded MLA, local EP experts, looped decoder with damp gates and cycle-1 prefix+window attention, DSA Lightning indexer with paged 128-d key caches and sparse top-2048 masks, chunked prefill/decode, checkpoint key mappings and streaming dequant load |
| `src/rope.py` | Interleaved MRoPE (`build_mrope_axis_map`, `build_rope_cos_sin`, `apply_rope`) and normalized Walsh-Hadamard transform |
| `src/loader.py` | MXFP8 `F8_E4M3` + UE8M0 `*_scale_inv` dequantization and mixed MXFP8/BF16 state-dict conversion |
| `src/attention.py` | `GlmLoopIndexer` (DSA top-K) and `GlmLoopMLA` (explicit + absorbed-latent sparse attention, shared-indexer reuse, weight loading) |
| `test/unit/` | 80 CPU tests: layout anchors, config validation, HF config registration, weight plan (tiny + full 117,064), checkpoint loading, plugin registration, MRoPE/Hadamard, MXFP8 loader, MLA/indexer parity, MoE routing/forward, loop repeat attention, full tiny-model logits parity, TP/EP plan, rank-local MXFP8 weight sharding, Neuron model prefill/paged-decode parity, long-context indexer/chunked-prefill parity, MXFP8 checkpoint load parity, dequantizing loader slices, Neuron factory/engine validation |

## P1 implementation (2026-12-25)

- **MRoPE (`src/rope.py`):** interleaved complex layout: adjacent channel pairs
  are rotated with the T/H/W axis map from `mrope_section` (all three axes use
  the token position for text) and written as `[real halves..., imag halves...]`.
  The indexer applies the same rotation to its leading 64 channels, then a
  normalized Hadamard transform (`scale = 128**-0.5`) to both query and key.
  The transform is orthogonal, so `q·k` is unchanged in exact arithmetic.
- **MLA (`src/attention.py: GlmLoopMLA`):**
  `q_a_proj → RMSNorm(eps=rms_norm_eps) → q_b_proj`; `kv_a_proj_with_mqa →
  RMSNorm → kv_b_proj`; RoPE on `q_rot`/`k_rot`; causal sparse softmax over the
  top-K selected keys; `o_proj`. `absorbed=True` folds `kv_b_proj`'s key rows
  into the query and its value rows after the latent attention; CPU parity
  against the explicit path is tested. Shared-indexer layers (`indexer_types:
  shared`) own no indexer and require `prev_topk_indices`.
- **DSA indexer (`src/attention.py: GlmLoopIndexer`):** `wq_b(q_resid)` gives 32
  heads × 128; `wk(x)` + LayerNorm(eps=1e-6) gives a shared key; scores are
  `sum_h (weights_proj(x)_h * 32**-0.5) * relu(q_h·k * 128**-0.5)`, causal
  masked then top-`min(index_topk, tokens)`. Matches the GLM-5.4 reference
  (Automodel/tokenspeed/xLLM) operation order; CPU tests compare against an
  independent brute-force reference.
- **MXFP8/BF16 loader (`src/loader.py`):** dequantizes `F8_E4M3` block scales
  from `U8` UE8M0 `*_scale_inv` (`weight * 2**(scale_byte - 127)` per 32-column
  block) and converts a checkpoint-like state dict into full-precision tensors
  that `GlmLoopMLA.load_weights` consumes.

## P2 implementation (2026-12-28)

- **Dense MLP + MoE (`src/moe.py`):** dense layers 0..2 are SwiGLU
  (`intermediate_size=12288`). Layers 3..77 are MoE: 256 routed SwiGLU experts
  (`moe_intermediate_size=2048`, top-8), float32 sigmoid `noaux_tc` router
  where `e_score_correction_bias` affects selection only, selected weights are
  the raw sigmoid scores normalized (`norm_topk_prob`) and scaled by
  `routed_scaling_factor=2.5`, plus one shared expert added unscaled.
- **Loop execution (`src/model.py`):** prelude layers 0..25 run once; loop
  layers 26..53 run `loop_cycles=2` times with per-cycle damp gates
  `beta = sigmoid(loop_region_gate_1_c(F.rms_norm(entry)))` and
  `hidden = entry + beta * (loop_out - entry)`; coda layers 54..77 then run,
  followed by final RMSNorm + untied LM head. Cycle 0 saves each loop layer's
  latent bank `cat(kv_a_layernorm(latent), rotated k_rot)` and DSA top-K
  selection. Cycle 1 queries from the new hidden state, selecting the saved
  first-cycle bank keys via cycle-0 top-K plus the local causal window
  (`loop_swa_window=128`) of the current-cycle bank in one softmax.
- **Shared indexer / anchors:** shared layers own no indexer and reuse the
  carried top-K; in cycle 1 each loop layer uses its own cycle-0 selection;
  the carry into coda is the last cycle-0 loop selection.
- **TP/EP plan (`src/parallel.py`):** validates divisibility and reports
  per-rank dims; on one `trn2.48xlarge` with TP64/EP64: 1 attention head,
  2,420 vocab rows, 192 dense channels, 32 MoE channels, 4 experts/rank
  (expert range (252, 256) on rank 63).
- **Tests (`test_moe.py`, `test_loop_attention_p2.py`, `test_full_model.py`):**
  13 new CPU tests compare dense/MoE forward, router selection, loop repeat
  attention (prefix selection + window, explicit/absorbed parity), and full
  tiny-model logits against an independent brute-force reference (tiny config:
  6 physical layers = 2 prelude + 2 loop × 2 cycles + 2 coda, T=10 >
  `index_topk=8`, `loop_swa_window=4`); damp-gate tests verify β≈0 removes the
  loop MLP contribution; TP/EP plan tests cover TP64/EP64 and invalid sizes.

## P3 progress (2026-12-28)

- **Rank-local weight sharding (`src/sharding.py`, 3 tests, 63 total pass):**
  maps every released checkpoint tensor (including MXFP8 `*_scale_inv`) to its
  TP/EP rank slice. Attention heads split `q_b_proj`/`kv_b_proj` rows and
  `o_proj` columns; low-rank MLA projections replicate, and P4 indexer input
  projections (`wq_b`, `wk`, `weights_proj`) split columns over TP with
  `k_norm` replicated; dense and
  shared-expert MLPs split gate/up rows and down columns; routed experts are
  owned per EP rank (TP=EP=64 → 4 complete experts/rank); embeddings/LM head
  split vocabulary rows; norms/router/loop gates replicate. Column shards and
  their scales require 32-column MXFP8 block alignment (all GLM-5.4 TP64
  slices satisfy it: 256/192/96/32 columns). Verified per-rank weight footprint
  on the full config: **12.78 GiB** (1.62 GiB replicated + 11.16 GiB sharded),
  leaving ~11 GiB of the 24 GiB logical-core HBM for KV/activations/graph.
- **vLLM Neuron short-context model (`src/neuron_model.py`, 17 tests, 80 total):**
  - Factory dispatch (`factory.py`) sends `from_configs` to the Neuron model
    under `vllm serve`/`LLM(...)` and validates the engine: BF16, TP divides
    heads/experts/MLP/vocab, `--enable-expert-parallel` required at TP > 1, no
    DP/PP/DCP/speculative decoding/prefix caching, and
    `max_model_len <= index_topk` (2048, where the DSA indexer selects every
    causal position and is skipped).
  - `GlmLoopForCausalLM` implements `from_configs`, `forward`, `get_kv_spec`,
    `bind_kv_cache`, `checkpoint_mappings`, `load_weights` for vLLM Neuron.
    It allocates 106 paged key-only latent-KV caches (`slots.{0..105}.attn`,
    width `kv_lora_rank + qk_rope_head_dim = 576`) and executes prelude (26),
    loop × 2 (28 each, cycle 1 attending to cycle-0 prefix plus the 128-token
    local window of its own bank), coda (24), loop damp gates, and LM head.
  - **Memory layout at TP=EP=64:** `q_a_proj` and `kv_a_proj_with_mqa` are
    combined into one `qkv_a` weight column-sharded over TP (96 hidden columns
    per rank, one float32 TP all-reduce per attention block); attention heads,
    dense/shared MLPs, router gate weights and vocabulary are TP-sharded;
    routed experts are EP-owned (4/rank); indexer weights are not loaded in
    this short-context path. BF16 weight footprint: **21.63 GiB/rank** (21.09
    experts + 0.34 attention + 0.08 shared + 0.06 embed/head + 0.04 qkv_a +
    0.02 dense + 0.003 router), vs 24.52 GiB if `q_a`/`kv_a` and the router
    were replicated; fits the 24 GiB logical-core HBM at LNC 2 with
    short-context KV caches.
  - **MXFP8 streaming loader (`src/neuron_weights.py`):** dequantizes only the
    covering `[1, 32]` scale blocks of each rank's row/column slices to BF16
    once at load, matching the `DeepSeek-V4` contrib loader contract. The
    forward pass never dequantizes.
  - **CPU validation:** tiny prefill and incremental paged-decode logits match
    the P2 CPU reference (`max abs diff 1.2e-7`); dequant loader slices and
    qkv_a fusion match the P1 `loader.dequantize_mxfp8_weight` reference.
- **Next steps:** MXFP8/FP8 kernels for speed and accuracy/GSM8K validation;
  the P4 DSA indexer for long context is described below.

### P3 device smoke (2026-12-28)

The full released `zai-org/GLM-5.4` checkpoint (727 GB download, 282 shards)
was served with this folder on one `trn2.48xlarge` Spot instance (16 chips,
64 logical NeuronCores at LNC 2, 24 GiB HBM per logical core) using
`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04`
(vLLM 0.32.0, vllm-neuron 0.32.0.1.3.0, torch 2.13.0, transformers 5.17.0) and
`pip install -e contrib/models/glm_loop`:

```bash
vllm serve /path/to/GLM-5.4 --served-model-name glm-5.4   --dtype bfloat16 --tensor-parallel-size 64 --enable-expert-parallel   --max-model-len 512 --max-num-batched-tokens 128 --max-num-seqs 1   --gpu-memory-utilization 1.0 --no-enable-prefix-caching --no-async-scheduling   --additional-config '{"logical_nc_config": 2, "neuron_config": {
      "on_device_sampling_config": {"all_greedy": true},
      "num_batched_tokens_buckets": [128], "num_seqs_buckets": [1]}}'
```

- **Weight load:** 282 shards streamed/dequantized per rank in **282 s**
  (10:13:25–10:18:40 UTC across ranks).
- **HBM:** vLLM reported **21.63 GiB model weights** per rank with a 0.36 GiB
  KV budget (`gpu_memory_utilization=1.0`, 24.00 GiB logical-core HBM).
- **First compile attempt OOM:** peak 30.49 GB = 21.82 GB I/O tensors + 8.10 GB
  intermediate tensors, because the unrolled loop-region expert weights needed
  transposed HBM copies (28 loop MoE layers x 3 expert matrices). Storing the
  expert parameters matmul-ready (`[L, H, I]` for gate/up, `[L, I, H]` for
  down, transposed once in the loader) removed the copies; recompile fitted.
- **Cold start:** trace/compile 10:18:41–11:37:24 UTC (~79 min for the
  106-slot prefill graph on 64 ranks), decode warmup + server ready at
  **11:38:54 UTC** (~86 min total from container start 10:12:34).
- **Smoke outputs (`temperature=0`):**
  - `/v1/completions` `"Count from one to ten: 1, 2, 3,"` (`max_tokens=12`):
    `" 4, 5, 6, 7,"` in 5.61 s.
  - `/v1/completions` `"Question: What is 17 multiplied by 23? Answer: 17 * 23 ="` (`max_tokens=8`):
    `" 391\n\nQuestion: What is"` in 3.69 s.
  - `/v1/chat/completions` `"What is the capital of France? Answer in one sentence."`
    (`max_tokens=96`): coherent reasoning followed by
    `"The capital of France is Paris."`, `finish_reason=stop`
    (24 prompt + 56 completion tokens in **27.27 s**, ~2.1 completion tok/s).
- **Scope:** single sequence, `max_model_len=512` (dense causal path, no DSA
  indexer), greedy on-device sampling, BF16 dequantized weights evaluated with
  PyTorch ops. This is a functional bring-up, not a performance-tuned kernel
  path; accuracy benchmarks, long-context indexer, and MXFP8/FP8 kernels remain
  future work.

## P4 progress (2026-12-28) — DSA indexer and long-context sparse attention

- **Indexer implementation (`GlmLoopNeuronIndexer` in `src/neuron_model.py`):**
  full-indexer physical layers (21 of 78 for GLM-5.4) load the released
  `indexer.{wq_b,wk,k_norm,weights_proj}` weights (MXFP8 `wq_b`/`wk` via
  dequantizing loaders; BF16 `k_norm`/`weights_proj`). For each forward it
  computes `wk(x) → LayerNorm(eps=1e-6) → MRoPE(leading 64) → normalized
  Hadamard(128)`, `wq_b(q_resid) → MRoPE → Hadamard`, and
  `weights_proj(x) * 32^-0.5`, then float32 head-weighted ReLU scores
  `sum_h w_h · relu(q_h·k·128^-0.5)`, masked to the request's causal keys and
  top-`min(index_topk, B*S)` selected.
- **Paged indexer key cache:** `get_kv_spec`/`bind_kv_cache` add one key-only
  cache per full physical layer (`indexer.{phys}.keys`, width
  `index_head_dim=128`): 21 extra caches for GLM-5.4. KV per token becomes
  106 × 576 + 21 × 128 = 127,488 bytes (BF16) before block padding.
- **Long-context attention masks:** selected indexer columns are scattered into
  a `[T, B*S]` mask and intersected with the causal/request mask. Shared-indexer
  layers reuse the carried top-K; full layers compute their own and update the
  carry. Loop cycle 0 records each loop layer's selection; cycle 1 reuses it as
  the cycle-0 prefix sparse mask and adds the 128-token local window of its own
  bank; coda inherits the last cycle-0 selection (full coda layers compute new).
- **Factory:** the `max_model_len <= index_topk` restriction is removed; the
  indexer path works for any context length (including chunked prefill).
- **Weight footprint:** indexer input projections are column-sharded over TP:
  `wq_b` splits `q_lora_rank` (4096 × 32 MXFP8 + 4096 × 1 scale per rank at
  TP64), `wk` splits `hidden_size` (128 × 96 + 128 × 3 scale), and
  `weights_proj` splits `hidden_size` (32 × 96 BF16); `k_norm` stays
  replicated. This keeps the TP64/EP64 footprint at **~21.64 GiB/rank**
  (21.63 GiB P3 + ~6 MiB sharded indexer weights) instead of ~22.0 GiB with a
  replicated indexer. Each full-indexer layer performs three fp32 all-reduces
  in forward (`wq_b`, `wk`, `weights_proj` partials).
- **CPU validation (80 tests total):** the tiny long-context test uses
  T=11 > `index_topk=8`, checks full prefill logits against the P2 reference,
  then chunked prefill (4+6 tokens) and a decode step at position 10 against
  the same reference; the MXFP8-checkpoint test also loads MXFP8 indexer
  weights/scales through the real mapping; a TP2 sharded-indexer test checks
  the three all-reduce partials against the unsharded indexer.
- **Not yet device-tested:** device compile/runtime of the indexer path plus
  its 21 indexer caches are next; a >2048-token smoke needs a new
  `trn2.48xlarge` Spot (notify before launching). Indexer input projections
  are column-sharded over TP so the weight footprint stays ~21.64 GiB/rank.

## M1 progress (2026-12-30) — chunked indexer and gathered sparse attention

Starting the long-context memory work from `INFERENCEX_GLM54_PLAN.md` M1
(`feat/shivam-glm54-m1-long-context`, stacked on the P4 branch):

- **Chunked indexer top-k (`GlmLoopNeuronIndexer`):** context blocks are
  streamed in chunks of at least `_INDEXER_CHUNK_TOKENS = 1024` tokens; each
  chunk computes its `[T, H, chunk]` scores and merges a running
  top-`min(index_topk, B*S)` by global cell index. The full `[B, S, 128]` key
  gather and `[T, H, B*S]` score tensor are never built. Equal scores break
  ties by lower global cell index; selection is deterministic across chunk
  shapes. `_indexer_chunk_blocks` grows the chunk for long contexts so decode
  scans 1M tokens in at most `_INDEXER_MAX_CHUNKS = 8` loop iterations while
  capping per-chunk scores at 16M floats (64 MiB); prefill T=128 at 1M context
  still needs 256; the remaining ~1M-prefill case needs the NKI scan kernel.
- **Neuron-friendly lowering of the chunk merge:** no `sort`/`argsort` in the
  graph. Each chunk merges with `torch.topk(sorted=False)` to get the k-th
  value, then `>`/`==`/`cumsum` over the combined candidates and a single
  `scatter_` compact the selected cells. Because previous chunks only hold
  smaller global cells and the current chunk appends ascending cells,
  combined column order is global-index order, so threshold ties pick the
  lower cell with `cumsum(equal) <= need`. The Python chunk loop has a static
  trip count for a fixed block-table width (unrolled by the compiler).
- **Gathered sparse attention (`GlmLoopNeuronMLA`):** instead of gathering the
  whole paged cache, expanding every context position through `kv_b_proj` and
  scoring `[T, H, K]` over all cells, the model gathers only the selected
  top-k cells per token (`_gather_selected_bank`) and, in the loop-cycle-1
  path, the selected cycle-0 prefix cells plus each token's own local window
  (`_gather_window_bank`). Both gathers are flat `index_select` on
  `cache.reshape(-1, width)` (no multi-index advanced indexing), with a
  byte-view `index_select` for FP8 caches. Attention runs per token in the
  absorbed latent form (`_absorbed_sparse_attention`): `kv_b_proj`'s k side is
  folded into the query (`q_nope @ w_kc`), scores are two 3D batched matmuls
  (`latent @ q_latent^T` + `rot @ q_rot^T`), and the v side is applied after
  `probs @ latent`; the gathered latent rows are never expanded per token
  through `kv_b_proj` (the explicit path re-projected `T * K` rows at
  prefill). A static head loop keeps TP64 to one matmul. The full context is
  never expanded; `_sparse_context_mask` and `_gather_cache` remain for
  tests/reference.
- **Hybrid dense/sparse context selection:** `_prefer_sparse_context` uses
  the gathered sparse path when its row count (`T * k_sel`, plus the cycle-1
  window) is at most the dense context rows (`B * S` / prefix+current); the
  dense path gathers the shared context bank once and runs
  `_absorbed_dense_attention` with the selected+causal mask. At P4 2304
  context, prefill T=128 picks dense (2304 rows vs 262k) and decode T=1 picks
  sparse (2048/2176 rows vs 2304/4608), so both lowered paths run on device.
- **Tests (80 total):** new chunked-indexer test exercises multiple chunks
  (forced `_INDEXER_CHUNK_TOKENS=8`) against a dense score reference; new
  all-zero-indexer tie-break test checks exact ties pick the lowest cells; new
  chunk-plan test covers 1M decode (8 chunks), P4 scale (3 chunks) and T=128
  prefill memory bound; new absorbed-vs-explicit sparse attention test checks
  the latent math per head; new dense-vs-sparse path parity test (forced
  sparse at T=20); new T=20 prefix-cache test restores a cloned
  cache (MLA + indexer keys for positions 0..10) into a fresh model and checks
  suffix-only prefill 11..19 matches full prefill; new T=20 long-context test
  checks full prefill and 7+7+5 chunked prefill plus decode across chunk
  boundaries. Existing P2
  reference, paged decode, MXFP8 load and TP2 sharded-indexer tests remain
  green.
- **FP8 KV cache support:** `_write_cache` handles `torch.float8_e4m3fn` caches
  (selected with `--kv-cache-dtype fp8_e4m3` by the vLLM Neuron runner) with
  static unit-scale clamping to the TRN2 e4m3 finite range (240). On device it
  uses float8 `index_put_` (same op as the dense FP8 contrib caches); CPU tests
  use a `uint8` flat-write fallback (CPU torch lacks float8 `index_put_`). The
  indexer chunk reads and both gathers use the byte-view `index_select` and
  cast back to the model dtype. FP8 KV halves latent+indexer KV
  (127,488 -> 63,744 B/token), enabling ~1 GiB/rank/seq at 1M context. CPU
  test: tiny T=11 long-context FP8-cache logits stay within max 0.012 / mean
  0.002 of the fp32 reference, plus clamp round-trip check.
- **Device runtime hardening:** runner block tables can pad trimmed/inactive
  slots with `-1`; negative block ids wrap in eager advanced indexing but are
  out-of-range in lowered `index_select`/indirect DMA and wedge the NEFF queue
  (`nrta status=1006`). `_safe_block_table` clamps block ids before every
  cache gather (dense bank, selected bank, window bank, indexer chunk read).
  Masked cache rows (uninitialized/padded) are zeroed before the absorbed
  matmuls so `0 * NaN` cannot poison `probs @ latent`. Regression test fills
  caches with NaN and pads the block table with `-1` for both dense and sparse
  paths.
- **Not yet device-tested / limitations:** the lowered chunk merge, flat
  gathers and 3D absorbed sparse attention are compile-friendly torch ops (no
  argsort/sort; topk, cumsum, scatter_, index_select, 3D matmul) but still
  need a P4-compile-on-Trn2 run. The chunk loop is statically unrolled for a
  fixed block-table width (≤3 chunks at P4 2304 context, 8 for long-context
  decode); long-context prefill (T=128 at 1M tokens) still needs a single NKI
  scan kernel with an internal block loop. Also still open: DCP/offload,
  native MXFP8/FP8 weight path, and device validation of FP8 KV.

## Run tests

The P0–P2 tests are CPU-only (no Neuron device, no weights):

```bash
pytest contrib/models/glm_loop/test/unit -q
# 80 passed
```

## Install (for later phases)

```bash
pip install -e contrib/models/glm_loop
```

This adds the `vllm.general_plugins` entry point `glm_loop = glm_loop_neuron:register`.

## Roadmap

| Phase | Scope | Status |
|---|---|---|
| **P0** | Base/skeleton: config parser, HF config registration, loop layout, weight index + expected-weight plan, plugin/factory registration, CPU tests | **DONE (skeleton)** |
| **P1** | MLA projections/attention + DSA indexer top-2048 + shared-indexer anchors; MXFP8/BF16 loader; per-layer CPU parity vs reference on tiny config | **DONE (CPU parity)** — `rope.py`, `loader.py`, `attention.py`; 17 new tests (47 total) |
| **P2** | 256-expert top-8 sigmoid routing + shared expert; prelude/loop×2/coda execution + loop gate; KV cache, TP/EP sharding; tiny logits parity | **DONE (CPU parity)** — 60 tests at P2 end |
| **P3** | Full 754B bring-up on `trn2.48xlarge` (MXFP8 on device, TP/EP, compile, short-context text smoke) | **DONE (device smoke)** — 21.63 GiB BF16 weights/rank + 0.36 GiB KV, chat `"The capital of France is Paris."`, 0 errors (see P3 device smoke above) |
| **P4** | DSA indexer long context, MXFP8/FP8 performance kernels, accuracy; vision encoder + projector, optional MTP | **DONE (device smoke) + M1 CPU start** — max_model_len=2304, 2100-token prompt served on trn2 (0 errors); chunked top-k indexer + gathered sparse attention CPU parity (80 tests); MXFP8/FP8 kernels, FP8 KV/offload, concurrency/MTP, accuracy, vision next |
| **P5** | Accuracy/latency benchmarks, docs, upstream PR | Planned |

### Why P0 is a standalone plugin

The official GLM-5.4 recipe needs vLLM nightly ≥ 0.37 (`vllm/vllm-openai:glm54`),
verified only on NVIDIA/AMD/Ascend; covex-neuron tracks vLLM 0.32.0 +
vllm-neuron 0.32.0.1.3.0 with transformers 5.17.0. The model's
`model_type: glm_loop` is also not in
transformers 5.27.1/PyPI or transformers main (2026-12-25), and vLLM main has
`Glm5Next*`/`Inkling2Loop*` but not `GlmLoopForConditionalGeneration`. The
skeleton therefore owns its config, layout and weight plan while remaining
compatible with a future vLLM/transformers sync.

Public references consulted for layout/graph facts (no code copied):
`NVIDIA-NeMo/Automodel` (`glm_loop` config/state-dict adapter),
`lightseekorg/tokenspeed` (`glm_loop.py`), `xLLM-AI/xllm` (`glm5_4.py`),
`Deep-Spark/vllm-iluvatar` (`glm_loop/layout.py`), and the released
`zai-org/GLM-5.4` config.json + safetensors headers/index.
