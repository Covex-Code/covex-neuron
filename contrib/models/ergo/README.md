# Contrib Model: Amazon Ergo (`ErgoForCausalLM`)

[Amazon Ergo](https://huggingface.co/Amazon-FMR/Ergo) is a 1.1T-parameter mixture-of-experts decoder: 64 layers, hidden size
8192, 64 query heads and 8 KV heads (head_dim 128), a 262,144-token vocabulary and up to 1M positions. Three of every four
layers use a 512-token sliding window (48 sliding, 16 global). Layer 0 is a dense MLP; the other 63 have 256 routed experts
(top 8, sigmoid router, ungated ReLU² experts, each with its own RMSNorm) plus a shared expert. The routed experts are released
in MXFP4.

This folder serves Ergo with vLLM on one `trn2.48xlarge` (16 Trainium2 chips, 64 logical NeuronCores at LNC=2) through the
`vllm-neuron` plugin, with a 512K context.

> **Note:** Contrib models are community contributions and may have limited testing or performance optimization compared to the
> officially-supported models under `vllm_neuron/model/`. The compatibility matrix below records exactly what was tested.

## How it runs

| Part | On Trn2 |
|---|---|
| Routed experts | MXFP4 converted at load to FP8 (e4m3) with one power-of-two scale per output row: exact except 13,571 of 33.8 billion blocks in three experts, whose tiny values are set to zero ([src/mxfp4.py](src/mxfp4.py)). Expert parallel: 4 experts per core. |
| Prefill MoE | NKI block-sparse kernel: each expert runs only on the tokens routed to it ([src/kernels/moe_cte.py](src/kernels/moe_cte.py)) |
| Decode MoE | NKI kernel that loops over the busy experts only, so idle experts cost no HBM traffic ([src/kernels/moe_tkg.py](src/kernels/moe_tkg.py)) |
| Attention | TP=64; the 16 global layers shard their KV over 8 ranks with decode context parallel (DCP=8); the sliding layers keep theirs replicated |
| KV cache | BF16. Optional: FP8 (e4m3, packed K) on the 16 global layers, with the 48 sliding layers kept in BF16 (see [FP8 KV cache](#fp8-kv-cache-global-layers-only)) |

## Usage

Use a Neuron environment with `vllm-neuron` 0.29.0.1.2.0 (we used the Neuron DLAMI venv
`/opt/aws_neuronx_venv_pytorch_inference_vllm_0_29_0_1_2_0`) and install this model. The install adds a `vllm.general_plugins`
entry point that registers Ergo in every vLLM process:

```bash
pip install -e contrib/models/ergo
```

**Tokenizer.** The checkpoint's `tokenizer_config.json` names an `ErgoTokenizer` class that transformers does not have. Make a
tokenizer folder that uses the same `tokenizer.json` with the generic fast tokenizer class:

```bash
CKPT=/path/to/Ergo TOK=/path/to/ergo-tok
mkdir -p $TOK
for f in tokenizer.json chat_template.jinja generation_config.json special_tokens_map.json; do
  [ -e $CKPT/$f ] && ln -sf $CKPT/$f $TOK/
done
python3 -c "import json,sys; c=json.load(open(sys.argv[1])); c['tokenizer_class']='PreTrainedTokenizerFast'; \
json.dump(c, open(sys.argv[2], 'w'), indent=2)" $CKPT/tokenizer_config.json $TOK/tokenizer_config.json
```

### Serve with the OpenAI-compatible server

```bash
export NEURON_SKIP_EFA_AFFINITY=1
export NEURON_LOGICAL_NC_CONFIG=2   # vllm-neuron 0.32 defaults to LNC 1; Ergo needs LNC 2
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=14400
export VLLM_NEURON_ERGO_SHARD_CACHE=/path/to/ergo-shards   # optional: keeps the converted weights for the next start

vllm serve /path/to/Ergo --tokenizer /path/to/ergo-tok --served-model-name ergo \
    --tensor-parallel-size 64 --decode-context-parallel-size 8 \
    --max-model-len 524288 --max-num-batched-tokens 2048 --max-num-seqs 32 \
    --enable-chunked-prefill --enable-prefix-caching \
    --kv-cache-dtype auto --gpu-memory-utilization 0.86 \
    --additional-config '{"neuron_config": {
        "on_device_sampling_config": {},
        "num_batched_tokens_buckets": [2048], "kv_segment_size_buckets": [2048],
        "num_seqs_buckets": [1, 2, 4, 8, 16, 32],
        "decode_context_length_buckets": [65536, 262144],
        "kv_cache_overcommit": true}}' \
    --port 8000
```

- **`--tensor-parallel-size 64 --decode-context-parallel-size 8`**: the FP8 experts take most of the HBM; DCP shards the global
  layers' KV, which leaves room for a 512K context and about 3.2M KV tokens. Other splits are untested, and the factory warns.
- **Prefill** runs in 2,048-token chunks; **decode** batches are padded to 1, 2, 4, 8, 16 or 32 sequences (padding rows route to
  no expert, but a padded slot still costs step time, so a main agent with one to three subagents runs in
  the batch-2 or batch-4 graph instead of batch 8).
- **`kv_cache_overcommit`** lets more sequences run than worst-case KV sizing allows. Use it with the scheduler fix
  in [#9](https://github.com/Covex-Code/covex-neuron/pull/9): without it, a prompt that cannot get KV blocks stalls
  the server.
- **Start-up time** (2026-12-08): 47 min with an empty compile cache, 29 min with a warm one, both with the converted weights
  already cached (`VLLM_NEURON_ERGO_SHARD_CACHE`). Without that cache, a start also converts the experts from MXFP4.

Ergo reasons before it answers. Pass `"chat_template_kwargs": {"enable_thinking": false}` in a request to skip the reasoning.

```bash
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
    "model": "ergo",
    "messages": [{"role": "user", "content": "What is the capital of France? Answer in one word."}],
    "max_tokens": 32, "temperature": 0,
    "chat_template_kwargs": {"enable_thinking": false}}'
```

### Settings

| Environment variable | Default | Meaning |
|---|---|---|
| `VLLM_NEURON_ERGO_SHARD_CACHE` | unset | Directory for a per-rank cache of the converted weights, keyed by checkpoint; later starts skip the MXFP4 conversion |
| `VLLM_NEURON_ERGO_MOE_REFERENCE` | `0` | `1` runs the routed experts in plain torch instead of the NKI kernels, to check the kernels' accuracy (slow) |

### FP8 KV cache (global layers only)

The 16 global layers can keep their KV cache in FP8 (e4m3, packed K layout); the 48 sliding-window layers keep BF16. Change
`--kv-cache-dtype auto` in the command above to

```bash
    --kv-cache-dtype fp8_e4m3 --kv-cache-dtype-skip-layers sliding_window
```

and add `"fp8_packed_kv": true` to `neuron_config`. The factory refuses FP8 KV without `--kv-cache-dtype-skip-layers
sliding_window` (all-layer FP8 would put the sliding layers in FP8) and refuses FP8 without `fp8_packed_kv`.

- The runner gives the BF16 sliding layers block size 16 and the FP8 global layers block size 32, so every layer has an
  8,192-byte page per rank and all layers share one block pool. `--block-size` and the DCP interleave stay 32.
- With DCP, use the default `mp` executor; the platform refuses `--distributed-executor-backend uni` with this flag.
- The checkpoint has no KV scales, so the global layers use scale 1.0. The sliding layers have no scales.

KV capacity per rank at `--gpu-memory-utilization 0.82`, computed from vLLM's KV sizing (an estimate, not measured):

| KV layout | Bytes per block (16 layers) | Blocks | KV cache size in the log (tokens) | vs BF16 |
|---|---:|---:|---:|---:|
| All BF16 | 16 x 16,384 | 11,046 | 2,332,374 | 1.00x |
| FP8 global, BF16 sliding | 16 x 8,192 | 22,092 | 3,973,437 | 1.70x |

The global layers' capacity doubles; the replicated BF16 sliding-window KV keeps the total below 2x.

## Compatibility Matrix

| Instance | Neuron SDK | vLLM / vllm-neuron | Python | Parallelism | Max context | KV cache | Status |
|---|---|---|---|---|---|---|---|
| `trn2.48xlarge` | 2.33 | 0.29.0 / 0.29.0.1.2.0 | 3.14 | TP=64, DCP=8, LNC=2 | 524,288 | BF16 | tested (accuracy and AgentX c1–c32) |
| `trn2.48xlarge` | 2.33 | 0.29.0 / 0.29.0.1.2.0 | 3.14 | other TP/DCP | – | – | untested |
| `trn2.48xlarge` | – | 0.32.0 / covex 0.32 | – | TP=64, DCP=8, LNC=2 | 524,288 | FP8 global layers, BF16 sliding layers | CPU tests only; not yet run on Trainium |
| any | – | – | – | – | – | FP8 on all layers | refused by the factory |

All results below used the same image, `ami-0a26df1b2cb2612ec` (us-east-2, Neuron DLAMI with vLLM 0.29.0.1.2.0 and SDK
2.33.1): `neuronx-cc` 2.28.7631.0, `nki` 0.7.0, `torch` 2.13.0, `transformers` 5.17.0, Neuron driver 2.31.8.0,
Python 3.14.4.

## Accuracy

On 2026-12-09, greedy decoding, the configuration above, this folder's code.

| Check | Result |
|---|---|
| GSM8K, all 1,319 test questions, reasoning off / on | **93.9 %** / **97.0 %** |
| Passkey in a haystack of 32K, 129K and 403K tokens, at 10 / 50 / 90 % depth | 12 / 12 |
| Copy a 219-word passage out of 30K and 128K contexts | exact |
| Tokenizer and chat template vs the checkpoint's files | 0 / 307 mismatches |

GSM8K sends many requests at once, so which requests share a decode step, and with it the float rounding, changes from
run to run. An earlier run (2026-12-08, the code before it moved here) scored 94.0 % / 97.2 %; 99 % / 97 % of its answers
were the same text, and the scores differ by 2 questions each. Single requests (passkey, copy, short prompts) gave the same
text in both runs.

The model card publishes no GSM8K score, so these are not compared with a reference deployment.

## Performance

AgentX (`semianalysis_cc_traces_weka_062126`, 512K context, one hour per point), P90 interactivity in tokens per second per user
([c1–c16](../../../benchmarks/results/2026-12-05-ergo-agentx-baseline.md),
c24–c32 with the scheduler fix in [#9](https://github.com/Covex-Code/covex-neuron/pull/9)):

| Concurrency | c1 | c4 | c8 | c16 | c24 | c32 |
|---|---:|---:|---:|---:|---:|---:|
| P90 `tok/s/user`, decode buckets `[1, 8, 16, 32]` | 13.97 | 11.48 | 4.34 | 0.97 | 0.57 | 0.46 |
| P90 `tok/s/user`, decode buckets `[1, 2, 4, 8, 16, 32]` (this recipe) | **19.87** | **12.76** | not rerun | not rerun | not rerun | not rerun |

The first row ran on the code before it moved into this folder; the results files name the commits. The second row
ran on this folder at `96f0d9e` ([results](../../../benchmarks/results/2026-12-10-ergo-decode-buckets.md)): with one
to three subagents beside the main agent, decode steps run in a batch-2 or batch-4 graph instead of batch 8. GSM8K is
unchanged; the cost is ~20 more minutes of compile on a cold start.

Above 8 users the KV cache holds far fewer tokens than the traces reuse, so evicted prefixes are computed again; that, not the
kernels, limits c16–c32.

## Example Checkpoints

- [`Amazon-FMR/Ergo`](https://huggingface.co/Amazon-FMR/Ergo), revision `746d7568105afa62f08e88f7632cef007897e1be` (tested).

## Testing

CPU tests (no Neuron devices, no weights), from the repository root:

```bash
VLLM_NEURON_CPU_MODE=1 pytest contrib/models/ergo/test/unit -v
```

The integration test serves the real checkpoint with the configuration above on a `trn2.48xlarge` and checks answers, a passkey
and greedy determinism:

```bash
pip install -e contrib/models/ergo
ERGO_MODEL_PATH=/path/to/Ergo ERGO_TOKENIZER_PATH=/path/to/ergo-tok NEURON_SKIP_EFA_AFFINITY=1 \
    pytest contrib/models/ergo/test/integration/test_model.py -v -s --timeout=10800
```
