# Instruction-tuning experiment

This directory contains a reproducible synthetic-data instruction-tuning study. See [PROTOCOL.md](PROTOCOL.md) for the planned methodology and [FINAL_RESULTS.md](FINAL_RESULTS.md) for completed runs, held-out metrics, and limitations.

## Review status

All 24 planned training runs are present. The held-out automatic evaluation uses 200 prompts for the base model and four primary seed-42 systems; a separate 50-prompt sample covers all adapters. The pairwise review file records one AI evaluator's blinded judgments. The two planned human forms remain unfilled, so no human preference or inter-rater result is reported. The AI counts are exploratory.

## Contents

- `data/`: pinned-source dataset, prepared splits, synthetic generations, and manifest.
- `conditions/`: condition-specific training JSONL files.
- `runs/`: adapter weights, adapter configs, and per-run provenance and metrics for 24 runs (seeds 42, 43, 44).
- `evaluations/`, `evaluations_full_test/`: saved generations on the fixed 50-prompt sample and full 200-prompt primary evaluation.
- `ai_review/`: anonymized A/B decisions and summary from a single AI evaluator.
- Python scripts: data preparation, generation, training, evaluation, and metric scoring.

## Recreate or rescore

Install the project's Python dependencies and log in to Hugging Face if gated model access is required. Model and dataset revisions are pinned in `PROTOCOL.md` and `run_config.json`.

From this directory, prepare data and conditions with:

```bash
python prepare_data.py
python generate_synthetic.py
python build_conditions.py
```

Train or evaluate a condition using the scripts' command-line help. Rescore saved held-out predictions with:

```bash
python score_automatic.py
python score_reviews.py
```

The adapters reference the pinned base model; tokenizer assets are intentionally not duplicated in every run directory.
