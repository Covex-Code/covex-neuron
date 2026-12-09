# COVEX changes vs stock vllm-neuron

Every change COVEX carries on top of upstream, in one place, so customers know what they get and the vllm-neuron community can pick any change. Each row is one squash commit on `main`.

| Change | Flag (set `0` for stock behavior) | Default on for | Result | Upstream status | Commit / PR |
|---|---|---|---|---|---|
| Qwen3-ASR audio-encoder MLP on the nkilib NKI kernel | `VLLM_NEURON_ASR_AUDIO_MLP_NKI` | Qwen3-ASR | +18% audio-s/s at concurrency 8, TTFT −25% to −46% ([results](benchmarks/results/2026-11-24-qwen3-asr-1.7b-audio-mlp-nki.md)) | Candidate: not yet sent | In review |
| Qwen3-ASR as two TP4 replicas behind a round-robin proxy, instead of one TP8 server ([recipe](examples/covex/qwen3_asr_two_replicas/serve.sh)); no engine code change | None: opt in by serving with the recipe | – | +34.9% audio-s/s at concurrency 8, −10.2% at concurrency 1, same WER ([results](benchmarks/results/2026-11-28-qwen3-asr-1.7b-two-tp4-replicas.md)) | COVEX-only: a deployment recipe, not engine code | This PR |
| Decode context parallel next to sliding-window KV groups (vLLM 0.29 patch + per-group slot mapping), and sliding-window decode tables rounded to a P_MAX tile per LNC core | None: changes only DCP runs with sliding-window layers (refused before) and sliding-window decode tables that were not a multiple of `lnc × 128` tokens (a 512-token window failed in neuronx-cc with `NCC_INKI016`) | – | Lets a model with sliding-window and full-attention layers shard only its full-attention KV (Amazon Ergo, issue #7). No change for in-tree models; contrib gemma4's decode table grows from 36 to 40 blocks (same outputs) | Candidate: not yet sent | This PR |
| Amazon Ergo (`ErgoForCausalLM`, 1.1T MoE, MXFP4 experts) as a contrib model: exact MXFP4→FP8 expert conversion and NKI MoE kernels for prefill and decode ([README](contrib/models/ergo/README.md)) | None: a separate package (`pip install -e contrib/models/ergo`); nothing changes until it is installed | – | Ergo on one `trn2.48xlarge` at 512K context, AgentX P90 13.97 `tok/s/user` at `c1` ([results](benchmarks/results/2026-12-05-ergo-agentx-baseline.md)); accuracy in the [README](contrib/models/ergo/README.md#accuracy) | Candidate: not yet sent (contrib model) | This PR |

**Upstream status values:**
- **Candidate:** generally useful, to be sent to vllm-project/vllm-neuron.
- **Sent:** `vllm-project/vllm-neuron#N` is open.
- **Merged upstream:** the change is dropped from COVEX at the next sync that contains it.
- **COVEX-only:** model- or customer-specific, with the reason stated.

**Picking a change into your own vllm-neuron:** each row is one commit. `git cherry-pick <sha>` applies it to stock vllm-neuron. Every commit carries a DCO `Signed-off-by`, like upstream requires.
