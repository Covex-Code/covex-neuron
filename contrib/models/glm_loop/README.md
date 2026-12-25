# Contrib Model: GLM-5.4 (`GlmLoopForConditionalGeneration`)

Reference checkpoint: [`zai-org/GLM-5.4`](https://huggingface.co/zai-org/GLM-5.4)
(`model_type: glm_loop`, `transformers_version: 5.28.0`). A 754B-parameter
MXFP8 mixture-of-experts multimodal model with ~32B active parameters and a
weight-shared looped middle decoder.

> **Status: P0 skeleton (2026-12-25).** This folder currently provides the
> config parser, loop layout, HF `AutoConfig` + vLLM `ModelRegistry` plugin
> registration, the weight index reader and the exact expected-weight plan.
> The model forward pass (MLA + DSA indexer, MoE, looped decoder execution,
> MXFP8 kernels, vision encoder) is **not implemented yet** and lands in
> P1–P4; see [Roadmap](#roadmap). `forward` raises `NotImplementedError`.
> Do not expect `vllm serve` to generate tokens from this commit.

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
| `src/model.py` | P0 skeleton: CPU weight loading against the plan; forward raises until P1/P2 |
| `test/unit/` | 30 CPU tests: layout anchors, config validation, HF config registration, weight plan (tiny + full 117,064), checkpoint loading, plugin registration |

## Run tests

The P0 tests are CPU-only (no Neuron device, no weights):

```bash
pytest contrib/models/glm_loop/test/unit -q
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
| **P1** | MLA projections/attention + DSA indexer top-2048 + shared-indexer anchors; MXFP8/BF16 loader; per-layer CPU parity vs reference on tiny config | Next |
| **P2** | 256-expert top-8 sigmoid routing + shared expert; prelude/loop×2/coda execution + loop gate; KV cache, TP/EP sharding; tiny logits parity | Planned |
| **P3** | Full 754B bring-up on `trn2.48xlarge` (MXFP8 on device, TP/EP, compile, short-context text smoke) | Planned |
| **P4** | Vision encoder + projector, long-context DSA performance, optional MTP | Planned |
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
