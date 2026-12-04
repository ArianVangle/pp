# Instruction tuning: corrected final results

Date: 2026-12-04

## Research question and scope

This teacher/student experiment asks whether adding synthetic instruction-response records changes supervised fine-tuning outcomes relative to a 500-example real-data baseline. The student is `Qwen/Qwen2.5-0.5B` at pinned revision `060db6499f32faf8b98477b0a26969ef7d8b9987`. Synthetic records were generated locally with the separate teacher `Qwen/Qwen2.5-1.5B-Instruct` at pinned revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`.

This is inspired by Self-Instruct, not an exact reproduction of its iterative task generation and expert-written novel-task evaluation ([Wang et al., 2023](https://arxiv.org/abs/2212.10560)). The held-out test is a split from the same Dolly source, so it measures performance on held-out examples from that source rather than transfer to unseen task families. The earlier TF-IDF and BANKING77 DistilBERT experiments are outside this primary question.

## Corrected training runs

The completed design contains 21 adapters across seeds 42, 43, and 44: `real500`, four synthetic doses, and two replay controls. The 15 baseline/synthetic adapters were retrained on the corrected corpus and clipping pipeline; the six replay-control adapters are the corrected replay runs. Every condition trained for three epochs with response-only causal loss, LoRA rank 8, learning rate `2e-4`, effective batch size 8, and a 512-token sequence budget. Prompt and answer clipping are tracked separately. The prompt encoder preserves the full instruction prefix and response marker while shortening only the context; the answer is capped separately with room reserved for EOS.

| Condition | Training rows | Composition | Steps / epoch | Target tokens / epoch | Prompt-clipped rows | Answer-clipped rows |
|---|---:|---|---:|---:|---:|---:|
| `real500` | 500 | 500 real | 63 | 32,093 | 40 | 38 |
| `synthetic250` | 750 | 500 real + 250 synthetic | 94 | 40,534 | 40 | 40 |
| `synthetic500` | 1,000 | 500 real + 500 synthetic | 125 | 49,902 | 40 | 40 |
| `synthetic1000` | 1,500 | 500 real + 1,000 synthetic | 188 | 66,624 | 40 | 40 |
| `synthetic2000` | 2,500 | 500 real + 2,000 synthetic | 313 | 101,644 | 40 | 41 |
| `replay500` | 1,000 | 500 real + 500 resampled real | 125 | 64,723 | 88 | 88 |
| `replay2000` | 2,500 | 500 real + 2,000 resampled real | 313 | 160,129 | 213 | 181 |

The replay controls receive more supervised response tokens per epoch than the same-size synthetic conditions: about 30% more for the 500 dose and 58% more for the 2,000 dose. Training exposure also rises with the synthetic dose, so this is not a token-matched estimate of the effect of data source alone. No replay adapters were trained at doses 250 or 1,000.

### Validation loss

Mean loss across the three seeds (lower is better):

| Condition | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---:|---:|---:|
| `real500` | 1.9156 | 1.9161 | 1.9206 |
| `synthetic250` | 1.9205 | 1.9232 | 1.9292 |
| `synthetic500` | 1.9240 | 1.9253 | 1.9325 |
| `synthetic1000` | 1.9237 | 1.9286 | 1.9363 |
| `synthetic2000` | 1.9297 | 1.9304 | 1.9387 |
| `replay500` | 1.9266 | 1.9791 | 2.0277 |
| `replay2000` | 2.0936 | 2.5011 | 2.7541 |

Replay validation loss rises notably, especially at 2,000 rows. The synthetic and replay sets have different target-token exposure, so this remains descriptive evidence for these runs rather than an exposure-controlled comparison.

## Full held-out evaluation

Greedy decoding was run on all 200 held-out prompts for the base model and all 21 adapters. All 22 CSVs contain the same 200 test IDs and were generated with batch size 16; the sidecar manifests include the batch size and prediction checksum. The table shows each trained condition averaged across its three seeds. Metrics compare each response with the single reference answer using Unicode word tokens; they measure lexical overlap and response length, not factuality or instruction-following quality on their own.

| System | ROUGE-L F1 | Unigram F1 | Mean response tokens |
|---|---:|---:|---:|
| Base | 0.2218 | 0.2941 | 86.54 |
| `real500` | 0.2658 | 0.3275 | 57.10 |
| `synthetic250` | 0.2731 | 0.3422 | 46.80 |
| `synthetic500` | 0.2772 | 0.3431 | 43.22 |
| `synthetic1000` | 0.2792 | 0.3445 | 39.55 |
| `synthetic2000` | 0.2753 | 0.3391 | 38.48 |
| `replay500` | 0.2679 | 0.3333 | 54.21 |
| `replay2000` | 0.2434 | 0.3119 | 49.85 |

### Synthetic doses paired against `real500`

Each dose is compared with `real500` at the matching seed on the same 200 prompts. The first delta column averages the three seed-specific means; the range shows the minimum and maximum of those three means.

| Synthetic dose | Mean Δ ROUGE-L F1 (seed range) | Mean Δ unigram F1 (seed range) |
|---|---:|---:|
| `synthetic250 − real500` | +0.0073 (+0.0016 to +0.0141) | +0.0147 (+0.0083 to +0.0256) |
| `synthetic500 − real500` | +0.0114 (+0.0089 to +0.0147) | +0.0157 (+0.0099 to +0.0212) |
| `synthetic1000 − real500` | +0.0134 (+0.0129 to +0.0139) | +0.0170 (+0.0119 to +0.0229) |
| `synthetic2000 − real500` | +0.0094 (+0.0077 to +0.0127) | +0.0116 (+0.0059 to +0.0152) |

All 12 seed-specific ROUGE-L paired prompt-bootstrap 95% intervals include zero. The full per-seed deltas and intervals for ROUGE-L, unigram F1, and response length are in `automatic_metrics_corrected.json`. These intervals resample prompts conditional on each trained checkpoint; they do not capture training-seed uncertainty. Three seeds provide only a descriptive range, not a precise population-level estimate.

The synthetic-vs-replay summaries are also in the JSON: mean ROUGE-L difference is +0.0093 for `synthetic500 − replay500` (seed means +0.0075 to +0.0118) and +0.0318 for `synthetic2000 − replay2000` (seed means +0.0250 to +0.0391). The token-exposure imbalance above remains a material limitation.

## Synthetic-data quality and review limits

The frozen `data/synthetic_clean.jsonl` contains 2,000 rows recovered from preserved teacher logs and fresh generation after strict validation. Non-string instruction/input/output fields are rejected before conversion, and the final synthetic pool has no normalized prompt overlap with train, validation, or test data. Provenance is matched on both prompt and answer; ambiguous lineage remains unknown. The corrected conditions were rebuilt from this pool.

A stratified heuristic audit sampled 160 rows (20 per category) and found no flagged items. This checks only the configured heuristics; it is not human verification and does not estimate factuality or error rate. The pairwise human-review forms remain unfilled, so no human preference or inter-rater result is reported. Legacy AI-generated judgments have incomplete provenance and are not used as primary evidence.

## Reproducibility and artifacts

The corrected pool, conditions, training configs, adapter checksums, evaluation CSVs, and manifests are checked in under `data/`, `conditions_corrected/`, `runs_corrected/`, and `evaluations_full_test_corrected/`. `automatic_metrics_corrected.json` contains the 22-system summary and all 18 paired comparisons. Run `python -m unittest discover -s instruction_tuning/tests` to run the regression tests.
