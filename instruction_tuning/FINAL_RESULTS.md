# Instruction tuning project: final results

Date: 2026-12-03

## Training completed

All 24 planned runs finished: eight data conditions, each with seeds 42, 43, and 44. The target was `Qwen/Qwen2.5-0.5B` at pinned revision `060db6499f32faf8b98477b0a26969ef7d8b9987`; training used response-only causal loss and LoRA rank 8 for three epochs, learning rate `2e-4`, max sequence length 512, effective batch size 8, CUDA bf16. Every run includes an adapter, train/validation hashes, and three epoch validation losses.

Human-authored records came from Dolly 15K, pinned revision `bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a` (CC BY-SA 3.0). The synthetic teacher was `Qwen/Qwen2.5-1.5B-Instruct`, pinned revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`.

| Condition | Rows | Composition |
|---|---:|---|
| `real500` | 500 | 500 unique human-authored |
| `real1000` | 1,000 | 1,000 unique human-authored |
| `synthetic250` | 750 | 500 human + 250 synthetic |
| `replay250` | 750 | 500 human + 250 resampled human |
| `synthetic500` | 1,000 | 500 human + 500 synthetic |
| `replay500` | 1,000 | 500 human + 500 resampled human |
| `synthetic1000` | 1,500 | 500 human + 1,000 synthetic |
| `replay1000` | 1,500 | 500 human + 1,000 resampled human |

## Validation loss

Mean validation loss across seeds 42, 43, and 44 (lower is better).

| Condition | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---:|---:|---:|
| `real500` | 1.9522 | 1.9522 | 1.9553 |
| `synthetic250` | 1.9570 | 1.9609 | 1.9672 |
| `replay250` | 1.9514 | 1.9714 | 1.9901 |
| `synthetic500` | 1.9645 | 1.9646 | 1.9700 |
| `replay500` | 1.9614 | 2.0071 | 2.0493 |
| `synthetic1000` | 1.9612 | 1.9650 | 1.9719 |
| `replay1000` | 1.9892 | 2.1208 | 2.2195 |
| `real1000` | 1.9441 | 1.9462 | 1.9504 |

Validation loss increased from epoch 1 to 3 in most conditions. `real1000` had the lowest validation loss overall. Synthetic-dose runs had lower validation loss than size-matched replay runs at epochs 2–3; this is a validation-set pattern, not by itself a quality conclusion.

## Held-out evaluation

- Generated deterministic answers for all 200 held-out human prompts from the base model and four primary seed-42 systems: `real500`, `synthetic500`, `replay500`, and `real1000`.
- Also generated answers for a fixed 50-prompt sample from the base model and every trained adapter (all 24 runs). CSVs are in `instruction_tuning/evaluations` and `instruction_tuning/evaluations_full_test` in the project archive.
- Automatic lexical metrics compare answers with the single reference answer. They support reproducible comparison, but do not fully measure factuality or instruction-following quality.

| System | ROUGE-L F1 | Unigram F1 | Mean response tokens |
|---|---:|---:|---:|
| Base | 0.2293 | 0.2993 | 86.71 |
| `real500_42` | 0.2609 | 0.3262 | 53.03 |
| `synthetic500_42` | 0.2766 | 0.3389 | 44.29 |
| `replay500_42` | 0.2671 | 0.3309 | 54.87 |
| `real1000_42` | 0.2701 | 0.3314 | 55.45 |

Paired bootstrap comparisons over the 200 prompts gave these ROUGE-L differences for `synthetic500_42`: +0.0096 vs `replay500_42` (95% interval: -0.0122 to +0.0322), +0.0066 vs `real1000_42` (-0.0102 to +0.0235), and +0.0157 vs `real500_42` (-0.0034 to +0.0359). Each interval includes zero, so these automatic comparisons do not establish a clear advantage.

## Pairwise answer review

A single AI evaluator compared the A/B responses blind to model identity on 50 prompts for each of the three seed-42 comparisons. The evaluator used the instruction and reference answer to judge relevance, correctness, completeness, and repetition. These are descriptive AI-evaluator counts; they are not human judgments and have no inter-rater agreement statistic. The two planned human-review forms were left unfilled, so the protocol's human-review component was not completed.

| Comparison | Preference after decoding | Tie |
|---|---|---:|
| `real500_42` vs `synthetic500_42` | `synthetic500_42`: 21; `real500_42`: 12 | 17 |
| `replay500_42` vs `synthetic500_42` | `synthetic500_42`: 23; `replay500_42`: 15 | 12 |
| `real500_42` vs `real1000_42` | `real500_42`: 15; `real1000_42`: 14 | 21 |

The AI comparisons lean toward `synthetic500_42` in the first two pairs, while the automatic paired intervals remain inconclusive. The AI review and lexical metrics are complementary indicators, not independent human judgments or proof of generalization.

## Project limits

This is a Self-Instruct-inspired teacher/student experiment, not an exact reproduction: it uses one human source dataset and a separate instruction-tuned teacher. This branch contains the summary, adapters, code, dataset manifests, and evaluation CSVs. The private answer key and unfilled human-review forms are omitted. Treat all preference counts as exploratory and do not claim a human preference result.
