<div align="center">
  <br>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/covex-logo-dark.svg">
    <img alt="covexcode" src="docs/assets/covex-logo-light.svg" height="58">
  </picture>
  <p>Open-source LLM inference engine for AWS Trainium, built on <a href="https://docs.vllm.ai/">vLLM</a>.</p>
  <p>
    <a href="#get-started">Get Started</a> &nbsp;·&nbsp;
    <a href="#benchmarks">Benchmarks</a> &nbsp;·&nbsp;
    <a href="#architecture">Architecture</a> &nbsp;·&nbsp;
    <a href="#documentation">Documentation</a>
  </p>
  <br>
</div>

Covex Neuron optimizes per-user token delivery on AWS Trainium as concurrency increases. Today it serves [Amazon Ergo](contrib/models/ergo/README.md), a 1.1T-parameter mixture-of-experts model with 512K context, on a single `trn2.48xlarge` Trainium2 instance.

## Benchmarks

Amazon Ergo AgentX P90 tokens/sec/user across `C1–C32` (`C8` means eight concurrent users), measured for one hour per concurrency level on one `trn2.48xlarge` (16 Trainium2 chips, `TP=64, DCP=8`, BF16 KV cache, 512K context).

| Release | C1 | C4 | C8 | C16 | C24 | C32 |
|---|---:|---:|---:|---:|---:|---:|
| [Dec 5–6, 2026 baseline](benchmarks/results/2026-12-05-ergo-agentx-baseline.md) (`buckets 1, 8, 16, 32`) | 14.0 | 11.5 | 4.34 | 0.97 | 0.57 | 0.46 |
| [Decode buckets 2, 4](benchmarks/results/2026-12-10-ergo-decode-buckets.md) *(preliminary)* | **19.9** (+42%) | **12.8** (+11%) | — | — | — | — |
| [Decode interleave (`vLLM 0.32`, opt-in)](benchmarks/results/2026-12-12-ergo-decode-interleave.md) *(preliminary)* | — | — | — | — | **5.38** (6.3× A/B) | — |
| [D-Stack: DSpark + FP8 Split KV + Offload (`vLLM 0.32`, opt-in)](benchmarks/results/2026-12-20-ergo-dstack-c24.md) *(preliminary)* | — | — | — | — | **6.28** (11.1× base) | — |

Preliminary: `Decode buckets 2, 4` was measured against the Dec 5–6 baseline on a separate `trn2.48xlarge` instance (with 1 profiling error at `C1` and `C4`, pending same-instance A/B validation). `Decode interleave` ([#21](https://github.com/Covex-Code/covex-neuron/pull/21)) was measured same-server on vLLM `0.32.0` / Neuron SDK `2.34` (`0` profiling errors, `0.85 → 5.38` P90 `tok/s/user`, `213` total `tok/s/chip`, `TTFT p90 1,317s`). **`D-Stack`** (native DSpark `K=7` + FP8 global / BF16 sliding split KV + async Host RAM KV offloading, merged opt-in via [#25](https://github.com/Covex-Code/covex-neuron/pull/25), [#26](https://github.com/Covex-Code/covex-neuron/pull/26), [#46](https://github.com/Covex-Code/covex-neuron/pull/46)) reaches **`6.28` P90 `tok/s/user`** (`11.1×` vs. Dec 6 `0.57`, `+16.9%` vs. `#21`), **`838` total `tok/s/chip`** (`3.42×` vs. Dec 6 `245`, `3.93×` vs. `#21`; `5.23` output `tok/s/chip`, `1.35M` Capacity Block / `5.20M` SA TCO `tok/$`), and **`268s` TTFT p90** (`4.9×` faster than `#21`, `0` errors across `415/415` reqs, GSM8K `94.54%`, `12/12` needles). Separately, **`MXFP4 SA-2`** (native 4-bit MXFP4 routed experts, `0` zeroed blocks, `8.73M` BF16 KV tokens, merged opt-in via [#42](https://github.com/Covex-Code/covex-neuron/pull/42), without DSpark yet) reaches **`925` total `tok/s/chip`** (`1.49M` CB / `5.74M` SA `tok/$`) and **`9.9s` TTFT p90** (`32×` faster than Dec 6 `318s`, `3.03` P90 `tok/s/user`, `510/510` reqs, `0` errors, GSM8K `94.09%`, `12/12` needles) — plotted alongside `D-Stack` below. Dashes denote concurrencies not rerun; full `C1–C32` zero-error sweep on the stacked stack is in progress. Sources: [C1–C16 baseline](benchmarks/results/2026-12-05-ergo-agentx-baseline.md) · [C24–C32 baseline](benchmarks/results/2026-12-06-ergo-agentx-c24-c32.md) · [Decode buckets 2, 4](benchmarks/results/2026-12-10-ergo-decode-buckets.md) · [Decode interleave](benchmarks/results/2026-12-12-ergo-decode-interleave.md) · [SA-2 MXFP4](benchmarks/results/2026-12-19-ergo-sa2-mxfp4.md) · [D-Stack C24](benchmarks/results/2026-12-20-ergo-dstack-c24.md) · [scoring script](benchmarks/agentx/score.py) · [all benchmarks](benchmarks/README.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/ergo-agentx-curve-dark.svg">
  <img alt="Amazon Ergo AgentX P90 tokens per second per user from C1 to C32" src="docs/assets/ergo-agentx-curve-light.svg" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/ergo-agentx-frontier-dark.svg">
  <img alt="Amazon Ergo AgentX throughput frontier, tokens per rental dollar, and P90 time to first token across C1 to C32" src="docs/assets/ergo-agentx-frontier-light.svg" width="100%">
</picture>

## Architecture

Covex Neuron combines vLLM continuous batching, hybrid sliding-window and global KV-cache context parallelism (DCP), and custom NKI MoE and attention kernels atop the AWS Neuron runtime.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/trainium-stack-dark.svg">
  <img alt="AWS Trainium software stack highlighting covex-neuron" src="docs/assets/trainium-stack-light.svg" width="100%">
</picture>

## Get Started

### 1. Install

Run on an AWS Neuron DLAMI environment (see the [Trainium Setup Guide](docs/getting-started/setup-guide.md) for SDK prerequisites and instance setup):

```bash
git clone https://github.com/Covex-Code/covex-neuron.git
cd covex-neuron
pip install --extra-index-url=https://pip.repos.neuron.amazonaws.com -e .
pip install -e contrib/models/ergo
```

### 2. Serve Amazon Ergo on `trn2.48xlarge`

Download the [`Amazon-FMR/Ergo`](https://huggingface.co/Amazon-FMR/Ergo) checkpoint to local NVMe and prepare the fast tokenizer folder once as shown in the [Amazon Ergo Serving Guide](contrib/models/ergo/README.md#usage). First startup takes ~47 minutes on an empty compile cache (~29 minutes warm when caching converted weights via `VLLM_NEURON_ERGO_SHARD_CACHE`):

```bash
export NEURON_SKIP_EFA_AFFINITY=1
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=14400
export VLLM_NEURON_ERGO_SHARD_CACHE=/path/to/ergo-shards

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

### 3. Send a Request

Pass `"enable_thinking": false` and a `max_tokens` cap for a quick non-reasoning check:

```bash
curl http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "ergo",
        "messages": [{"role": "user", "content": "Explain prefix caching in one sentence."}],
        "max_tokens": 64,
        "chat_template_kwargs": {"enable_thinking": false}
    }'
```

## Documentation

- [Amazon Ergo Serving Guide](contrib/models/ergo/README.md) — Tokenizer setup, weight shard caching, parallelism flags, and accuracy results.
- [Trainium Setup Guide](docs/getting-started/setup-guide.md) — AWS Neuron SDK prerequisites, DLAMI environments, and instance configuration.
- [Benchmark Suite & Standard](benchmarks/README.md) — Reproducible 1-hour AgentX `C1–C32` P90 methodology and historical runs.
- [Engineering Changelog](COVEX_CHANGES.md) — Runtime, scheduler, and NKI kernel changes relative to upstream [`vllm-neuron`](https://github.com/vllm-project/vllm-neuron).
- [Contributing Guide](CONTRIBUTING-COVEX.md) · [Plugin Documentation](docs/) · [GitHub Issues](https://github.com/Covex-Code/covex-neuron/issues) · [Apache-2.0 License](LICENSE)
