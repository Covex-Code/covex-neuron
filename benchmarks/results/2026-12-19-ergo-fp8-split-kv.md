# Ergo FP8 Global / BF16 Sliding Split KV Pool (`VLLM_NEURON_KV_SPLIT_POOL=1`)

> **Internal and unofficial (`C24` validation; not a 6-point headline curve promotion).**

- **Hardware / SDK**: 1× `trn2.48xlarge` (`TP=64, DCP=8, LNC=2`), vLLM `0.32.0`, `vllm-neuron` `0.32.0.1.3.0`, Neuron SDK `2.34`
- **Same-instance paired A/B (`2026-12-19`, Host Offload BF16 vs Host Offload + FP8 Split KV, `MEM=0.78`)**:
  - Total throughput: `403.2 -> 459.7 tok/s/chip` (**+14.0%**)
  - TTFT P90: `718.5s -> 298.3s` (**-58.5%**)
  - E2E-norm P90: `0.217 -> 0.440` (**2.03×**)
  - Accuracy: GSM8K `1,247 / 1,319` (`94.54%`), `12 / 12` needles (`0` errors)
- **Full-stack verified 1-hour C24 (`2026-12-20`, FP8 Split KV + Host Offload #46 + DSpark #25)**:
  - `P90 = 6.283 tok/s/user`, `838.0 tok/s/chip`, `TTFT P90 = 268.17s`, `415 / 415` OK, `0` errors (see `benchmarks/results/2026-12-20-ergo-dstack-c24.md`).
