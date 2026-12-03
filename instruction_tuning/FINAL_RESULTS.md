# Instruction tuning: corrected final results

Date: 2026-12-04

## Research question and scope

This teacher/student experiment asks whether adding synthetic instruction-response records improves supervised fine-tuning compared with replaying the same number of human-authored Dolly records. The student is `Qwen/Qwen2.5-0.5B` at pinned revision `060db6499f32faf8b98477b0a26969ef7d8b9987`. Synthetic data was generated locally with the separate teacher `Qwen/Qwen2.5-1.5B-Instruct` at pinned revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`.

This is inspired by Self-Instruct, not an exact reproduction of its iterative task generation and expert-written novel-task evaluation ([Wang et al., 2023](https://arxiv.org/abs/2212.10560)). The held-out test is a split from the same Dolly source, so it measures performance on held-out examples from that source rather than transfer to unseen task families. The earlier TF-IDF and BANKING77 DistilBERT experiments are outside this primary question.

## Corrected training runs

The corrected comparison includes four conditions and three random seeds (42, 43, 44):

| Condition | Training rows | Composition |
|---|---:|---|
| `synthetic500` | 1,000 | 500 human-authored + 500 synthetic |
| `replay500` | 1,000 | 500 human-authored + 500 resampled human |
| `synthetic2000` | 2,500 | 500 human-authored + 2,000 synthetic |
| `replay2000` | 2,500 | 500 human-authored + 2,000 resampled human |

All 12 corrected runs completed three epochs with response-only causal loss and LoRA rank 8, learning rate `2e-4`, effective batch size 8, and a 512-token sequence budget. Prompt and target clipping are now tracked separately. The canonical prompt encoder preserves the full instruction prefix and response marker while shortening only the context; the answer is capped separately with room reserved for EOS.

| Condition | Optimizer steps | Supervised target tokens / epoch | Prompt-clipped rows | Answer-clipped rows |
|---|---:|---:|---:|---:|
| `synthetic500` | 375 | 51,545 | 40 | 40 |
| `replay500` | 375 | 64,723 | 88 | 88 |
| `synthetic2000` | 939 | 105,700 | 40 | 44 |
| `replay2000` | 939 | 160,129 | 213 | 181 |

Row counts do not equal training exposure: replay conditions contain about 26% more supervised response tokens per epoch at 500 and 51% more at 2,000. Treat that as a material limitation when interpreting the data-source comparison.

### Validation loss

Mean loss across the three seeds (lower is better):

| Condition | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---:|---:|---:|
| `synthetic500` | 1.9265 | 1.9268 | 1.9351 |
| `replay500` | 1.9266 | 1.9791 | 2.0277 |
| `synthetic2000` | 1.9303 | 1.9296 | 1.9379 |
| `replay2000` | 2.0936 | 2.5011 | 2.7541 |

Validation loss rises notably for replay, especially at 2,000 rows. The synthetic and replay sets have different target-token exposure, so this is descriptive evidence for these runs rather than an exposure-controlled causal estimate.

## Full held-out evaluation

Greedy decoding was run on all 200 held-out prompts for the base model and all 12 corrected adapters. The table shows the mean across the three seeds for each condition. Metrics compare each response with the single reference answer using Unicode word tokens; they measure lexical overlap and response length, not factuality or instruction-following quality on their own.

| System | ROUGE-L F1 | Unigram F1 | Mean response tokens |
|---|---:|---:|---:|
| Base | 0.2226 | 0.2911 | 87.10 |
| `synthetic500` | 0.2800 | 0.3435 | 42.91 |
| `replay500` | 0.2675 | 0.3313 | 55.13 |
| `synthetic2000` | 0.2825 | 0.3479 | 37.83 |
| `replay2000` | 0.2444 | 0.3116 | 49.61 |

Paired prompt-bootstrap intervals are conditional on each trained checkpoint and do not capture training-seed uncertainty. For `synthetic500` versus `replay500`, the mean ROUGE-L difference across seeds is +0.0125; seed-specific means range from +0.0036 to +0.0216, and the 95% prompt-bootstrap intervals include zero for all three seeds. For `synthetic2000` versus `replay2000`, the mean difference is +0.0381; seed-specific means range from +0.0289 to +0.0486, with positive prompt-bootstrap intervals in all three checkpoints. These are descriptive results from three seeds and a same-source test split; the token-exposure imbalance above remains.

Detailed scores and paired-bootstrap outputs are in `automatic_metrics_corrected.json`; generated responses and manifests are in `evaluations_full_test_corrected/`. The scorer describes the bootstrap and its limits in the JSON output.

## Synthetic-data quality and review limits

The corrected synthetic set uses strict schema and near-duplicate filters. A stratified heuristic audit sampled 160 rows (20 per category) and found no flagged items. This checks only the configured heuristics; it is not human verification or a measured factuality/error rate. Generation logs and lineage metadata are retained, and unknown provenance fields remain explicitly unknown.

The existing pairwise answer file contains AI-generated judgments whose original reviewer model, prompt, and decoding settings were not saved. An audit corrected exact duplicate answers to ties; the remaining judgments are exploratory and cannot be reproduced from the saved artifacts. They are not human preferences and are not used as the primary quality result.

## Reproducibility and artifacts

Training configs record model/data hashes, clipping counts, optimizer steps, software versions, and adapter checksums. Evaluation sidecars record model and adapter hashes, evaluation-data hash, settings, and example IDs. Run `python -m unittest discover -s instruction_tuning/tests` to run the regression tests.
