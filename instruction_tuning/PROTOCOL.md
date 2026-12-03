# Experimental protocol

## Research question

Does adding synthetic instruction-response records improve supervised fine-tuning of a small causal language model compared with training on the same number of resampled human-authored records?

## Data and models

- Human source: Databricks Dolly 15K, pinned revision `bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a` (CC BY-SA 3.0; retain attribution).
- Target: `Qwen/Qwen2.5-0.5B`, pinned revision `060db6499f32faf8b98477b0a26969ef7d8b9987`.
- Synthetic teacher: `Qwen/Qwen2.5-1.5B-Instruct`, pinned revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`.
- Split: 500 core train, 500 additional real, 200 validation, and 200 held-out human test prompts. Exact normalized prompt overlap is removed before splitting.
- Synthetic generation may use core train examples only. Preserve raw prompts and generations in `synthetic_generation_log.jsonl`.

## Conditions and comparisons

Conditions are `real500`, `real1000`, synthetic-dose (core 500 plus 250/500/1000 synthetic rows), and matched real-replay-dose (core 500 plus 250/500/1000 resampled core-real rows). All conditions use the same target model, training settings, and validation set.

Primary comparison: `synthetic500` vs `replay500`, matched at 1,000 training rows. Secondary comparisons: `synthetic500` vs `real1000`; dose trends across 250/500/1000 synthetic records; `real500` is a small-data baseline. Run paired seeds 42, 43, and 44.

## Training and evaluation

Use response-only causal loss with EOS supervision, LoRA rank 8 on attention projections, learning rate 2e-4, three epochs, maximum sequence length 512, effective batch size 8, and fixed seed per paired run. Record training configuration, input hashes, epoch validation loss, and training metrics for every run.

Generate deterministic answers for the held-out human test prompts from the base model and trained adapters. Use the same prompts and decoding settings for all systems. Create randomized, blinded pairwise review forms for two independent reviewers; reviewers judge instruction following and relevance with the reference answer as guidance. Decode the answer key only after both forms are complete and report agreement and preference counts. Do not claim a synthetic-data benefit from training or validation loss alone.

## Interpretation limits

This is a Self-Instruct-inspired teacher/student experiment, not an exact reproduction of Self-Instruct. The teacher is a separate instruction-tuned model, Dolly is a single human dataset, and the target is a 0.5B model. Synthetic quality and held-out judgments require human review. Report any deviations, missing runs, and compute constraints explicitly.
