# Amazon Ergo: optimization-suite AgentX result extract

- **Date:** 2026-12-13
- **Candidate engine:** `Covex-Code/covex-neuron`, PR [#27](https://github.com/Covex-Code/covex-neuron/pull/27), branch `port/ergo-optimization-suite`, commit [`6195a0f`](https://github.com/Covex-Code/covex-neuron/commit/6195a0f777be717dbe1cb01b0127000f5a1b259c)
- **PR base:** `d218c77f5f2aa8fd710e4abf3a5ef2ceda39b215`
- **Model:** `Amazon-FMR/Ergo` (`ErgoForCausalLM`)
- **Instance / parallelism:** `trn2.48xlarge`, 16 Trainium2 chips; TP=64, DCP=8, LNC=2 (configuration stated in the PR benchmark description; aggregate extract records 16 chips)
- **Software:** Neuron SDK 2.33.x; vLLM 0.29.0 / `vllm-neuron` 0.29.0.1.2.0 (as stated in the PR benchmark description)
- **Workload:** AgentX long-context; reference dataset `semianalysis_cc_traces_weka_062126`; concurrency C1, C4, C8, C16, C24
- **Server entry point:** `examples/vllm_neuron/models/ergo/serve_agentx_longctx.sh` with `ERGO_MODEL_PATH` set. The exact environment overrides and fully expanded launch command are not present in the supplied aggregate extract.
- **Scoring:** P90 interactivity, `p90_interactivity_tok_s_per_user`, in tokens/second/user. The exact client invocation and scorer command/version are not present in the supplied aggregate extract.
- **Checkpoint revision:** Candidate extract does not independently record the checkpoint revision. The historical reference artifacts use `746d7568105afa62f08e88f7632cef007897e1be`.

## Headline comparison

Higher P90 interactivity is better. The C1-C16 reference values come from the 2026-12-05 Ergo AgentX baseline. C24 uses the 2026-12-06 scheduler-fixed reference result.

| Metric | Concurrency | Reference baseline | This PR | Change |
| --- | --- | ---: | ---: | ---: |
| P90 interactivity (tok/s/user) | C1 | 13.967 | 24.667 | +76.6% |
| P90 interactivity (tok/s/user) | C4 | 11.475 | 9.604 | -16.3% |
| P90 interactivity (tok/s/user) | C8 | 4.336 | 5.422 | +25.0% |
| P90 interactivity (tok/s/user) | C16 | 0.965 | 5.285 | +447.7% |
| P90 interactivity (tok/s/user) | C24 | 0.567 | 5.440 | +859.4% |

Reference artifacts:
- C1-C16: [2026-12-05 Ergo AgentX baseline](2026-12-05-ergo-agentx-baseline.md)
- C24: [2026-12-06 scheduler-fixed C24/C32 result](2026-12-06-ergo-agentx-c24-c32.md)

These are historical reference comparisons, not a controlled same-instance, same-settings A/B captured in this aggregate extract. The C24 reference is the scheduler-fixed result rather than the 2026-12-05 pre-fix run.

## Candidate metrics

The following values are transcribed from the supplied `Ergo-run1-res.txt` aggregate output.

| Concurrency | P90 interactivity (tok/s/user) | Mean interactivity (tok/s/user) | TTFT p50 / p90 (s) | ITL p50 / p90 (ms) | E2E p50 / p90 (s) | Input tok/s | Output tok/s | Output tok/s/chip | Mean input / output tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 | 24.667 | 25.00 | 2.06 / 5.93 | 39.34 / 40.54 | 16.09 / 142.04 | 5415.2 | 21.63 | 1.352 | 213106 / 851 |
| C4 | 9.604 | 13.49 | 1.36 / 23.39 | 67.05 / 104.12 | 10.06 / 183.81 | 5022.8 | 34.17 | 2.135 | 90199 / 614 |
| C8 | 5.422 | 7.23 | 18.80 / 280.81 | 141.11 / 184.44 | 35.54 / 379.65 | 3229.1 | 12.57 | 0.786 | 85351 / 332 |
| C16 | 5.285 | 6.24 | 35.55 / 216.71 | 176.82 / 189.205 | 112.80 / 330.58 | 7486.6 | 35.76 | 2.235 | 88421 / 422 |
| C24 | 5.440 | 6.26 | 41.80 / 211.33 | 173.11 / 183.814 | 97.02 / 378.59 | 7566.3 | 40.42 | 2.526 | 85222 / 455 |

## Request/error counters from the aggregate extract

The supplied summary reports the counters below. It does not provide a phase-separated profiling-versus-warmup breakdown, so these values are kept under their original field names rather than reclassified.

| Concurrency | Profiled | Total | Warmup dropped | Error dropped | Error type |
| --- | ---: | ---: | ---: | ---: | --- |
| C1 | 92 | 95 | 2 | 3 | `InvalidInferenceResultError`: 3 |
| C4 | 101 | 110 | 8 | 6 | `InvalidInferenceResultError`: 6 |
| C8 | 40 | 56 | 16 | 10 | `InvalidInferenceResultError`: 10 |
| C16 | 205 | 240 | 35 | 24 | `InvalidInferenceResultError`: 24 |
| C24 | 215 | 266 | 51 | 36 | `InvalidInferenceResultError`: 36 |

## Accuracy

The supplied AgentX aggregate extract does not contain candidate-specific GSM8K, logit-match, passkey, or greedy-parity results. Earlier Ergo reference accuracy measurements are documented in [the Ergo model README](../../contrib/models/ergo/README.md); they are not attributed here to this candidate run.

## Scope and provenance notes

- The score values and counters above are transcribed from the supplied aggregate result extract.
- The extract does not include raw per-request profile exports, a candidate `valid_submission` field, phase-separated request/error accounting, the exact client command, the fully expanded server command, or the scorer command/version.
- The instance and software configuration above are those stated in the PR benchmark description; the aggregate extract itself records `chips: 16`.
- The reported counters include `InvalidInferenceResultError` entries. They are disclosed above and are not silently treated as successful requests.
- This report records the available candidate metrics. It does not claim a controlled same-instance A/B validation or a new candidate-specific accuracy result.
