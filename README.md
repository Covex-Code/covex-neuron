<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/covex-logo-dark.svg">
  <img alt="Covex Neuron" src="docs/assets/covex-logo-light.svg" height="48">
</picture>

An open-source inference engine for **AWS Trainium**, built on [vLLM](https://docs.vllm.ai/) ([`vllm-neuron`](https://github.com/vllm-project/vllm-neuron)).

We optimize for one thing — how fast each user receives tokens as concurrency increases.

Today, Covex Neuron serves [Amazon Ergo](contrib/models/ergo/README.md), a 1.1T-parameter MoE model with 512K context, on a single `trn2.48xlarge` Trainium2 instance.

**[Get started →](contrib/models/ergo/README.md#usage)** · [Trainium setup](docs/getting-started/setup-guide.md) · [All benchmarks](benchmarks/README.md) · [Changes vs. stock `vllm-neuron`](COVEX_CHANGES.md)

---

## Amazon Ergo on Trainium2: AgentX P90 (`tok/s/user`)

Measured on one `trn2.48xlarge` instance (16 Trainium2 chips, `TP=64, DCP=8`, BF16 KV cache, 512K context) for one hour per concurrency level. Concurrency denotes simultaneous active users (`C8` means eight concurrent users). Source runs: [Dec 5–6 baseline (`C1–C16`)](benchmarks/results/2026-12-05-ergo-agentx-baseline.md) · [Dec 5–6 baseline (`C24–C32`)](benchmarks/results/2026-12-06-ergo-agentx-c24-c32.md) · [Decode buckets `2, 4` (`C1, C4`)](benchmarks/results/2026-12-10-ergo-decode-buckets.md) · [scoring script](benchmarks/agentx/score.py).

| Release | C1 | C4 | C8 | C16 | C24 | C32 |
|---|---:|---:|---:|---:|---:|---:|
| **Dec 5–6, 2026 baseline** (`buckets [1, 8, 16, 32]`) | 14.0 | 11.5 | 4.34 | 0.97 | 0.57 | 0.46 |
| **Decode buckets `2, 4` ([results](benchmarks/results/2026-12-10-ergo-decode-buckets.md))** | **19.9 (+42%)** | **12.8 (+11%)** | *4.34\** | *0.97\** | *0.57\** | *0.46\** |

*\*`C8–C32` dispatch to the same batch-8/16/32 decode graphs and `3.16M`-token KV pool as the Dec 5–6 baseline and were not rerun for this change.*

![Amazon Ergo AgentX P90 progress curve from C1 to C32 comparing the December 5-6, 2026 baseline with decode buckets 2 and 4](docs/assets/ergo-agentx-curve.svg)

---

## Trainium Software Stack

`covex-neuron` focuses today on production online and agentic inference—combining vLLM serving, hybrid sliding-window and global KV-cache parallelism, custom NKI kernels, and reproducible `C1–C32` P90 gates on AWS Trainium2, while expanding across additional workloads and deployment layers of the Trainium stack.

![Trainium software stack highlighting where covex-neuron fits today for production inference](docs/assets/trainium-stack.svg)

---

## Installation

```bash
git clone https://github.com/Covex-Code/covex-neuron.git
cd covex-neuron
pip install --extra-index-url=https://pip.repos.neuron.amazonaws.com -e .

# Optional: install the Amazon Ergo contrib package
pip install -e contrib/models/ergo
```

For Neuron SDK environment prerequisites and instance selection, see the [Setup Guide](docs/getting-started/setup-guide.md).

## Quick Start

Follow the [Amazon Ergo serving recipe](contrib/models/ergo/README.md#usage) for `trn2.48xlarge`, or serve an in-tree model with `vllm serve`:

```bash
vllm serve openai/gpt-oss-20b \
    --tensor-parallel-size 8 \
    --max-model-len 8192 \
    --max-num-batched-tokens 4096 \
    --max-num-seqs 4
```

## Documentation & Contributing

- **Amazon Ergo serving recipe & accuracy:** [`contrib/models/ergo/README.md`](contrib/models/ergo/README.md)
- **Benchmark index & C1–C32 reporting standard:** [`benchmarks/README.md`](benchmarks/README.md)
- **Covex change registry & contribution guide:** [`COVEX_CHANGES.md`](COVEX_CHANGES.md) · [`CONTRIBUTING-COVEX.md`](CONTRIBUTING-COVEX.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md)
- **vLLM-Neuron plugin guides & upstream docs:** [`docs/`](docs/) · [AWS Neuron vLLM Documentation](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/vllm-neuron/docs/index.html)
- **Issues & License:** [GitHub Issues](https://github.com/Covex-Code/covex-neuron/issues) · Apache-2.0
