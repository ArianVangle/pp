# Instruction-tuning experiment

This directory contains a reproducible synthetic-data instruction-tuning study. See [PROTOCOL.md](PROTOCOL.md) for the planned methodology and [FINAL_RESULTS.md](FINAL_RESULTS.md) for completed runs, held-out metrics, and limitations.

## Review status

The original 24 runs in `runs/` and their outputs were produced before the prompt/answer truncation fix; they are retained as historical artifacts and are not used for corrected primary comparisons. The corrected core and +2000 comparisons are recorded separately in `runs_corrected/` and `evaluations_full_test_corrected/`. The two planned human forms remain unfilled, so no human preference or inter-rater result is reported. Legacy AI counts are exploratory and missing judge provenance.

## Contents

- `data/`: pinned-source dataset, prepared splits, synthetic generations, and manifest.
- `conditions/`: condition-specific training JSONL files.
- `runs/`: historical adapter outputs from the original 24 runs.
- `runs_corrected/`: corrected primary and +2000 dose adapters with per-run provenance and metrics.
- `evaluations/`, `evaluations_full_test/`: historical generations from the original pipeline.
- `evaluations_full_test_corrected/`: full 200-prompt outputs for corrected primary and +2000 dose systems, with cache manifests.
- `conditions_corrected/`: filtered synthetic/replay training conditions, including +2000.
- `ai_review/`: anonymized A/B decisions and summary from a single AI evaluator.
- Python scripts: data preparation, generation, training, evaluation, and metric scoring.

## Recreate or rescore

Use Python 3.12. For CUDA training, install PyTorch 2.7.1 using the official wheel matching the CUDA runtime, then install the pinned packages:

~~~bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r instruction_tuning/requirements-training.txt
~~~

Model and dataset revisions are pinned in the protocol and each run manifest. Public Hugging Face model access is required to create new runs; saved adapters and CSVs can be rescored offline.

Run commands from the repository root. Generation uses the pinned teacher and the recorded deterministic sampling seed; quality filters reject malformed schema, obvious list-count errors, repeated articles, duplicate prompts, and near-duplicate prompts:

~~~bash
python instruction_tuning/prepare_data.py
python instruction_tuning/generate_synthetic.py
python instruction_tuning/build_conditions.py
~~~

Train the corrected primary pair and matched +2000 conditions on all three paired seeds, then evaluate the complete held-out set:

~~~bash
python instruction_tuning/run_experiment.py --condition-names synthetic500 replay500 synthetic2000 replay2000 --seeds 42 43 44
python instruction_tuning/evaluate.py --conditions synthetic500 replay500 synthetic2000 replay2000 --seeds 42 43 44 --limit 0
python instruction_tuning/analyze_training_budget.py
python instruction_tuning/score_automatic.py --evaluations instruction_tuning/evaluations_full_test_corrected --output instruction_tuning/automatic_metrics_corrected.json --systems base synthetic500_42 replay500_42 synthetic500_43 replay500_43 synthetic500_44 replay500_44 synthetic2000_42 replay2000_42 synthetic2000_43 replay2000_43 synthetic2000_44 replay2000_44 --compare synthetic500_42:replay500_42 synthetic500_43:replay500_43 synthetic500_44:replay500_44 synthetic2000_42:replay2000_42 synthetic2000_43:replay2000_43 synthetic2000_44:replay2000_44
~~~

Verify source-level checks and run the stratified synthetic-quality audit with:

~~~bash
python -m unittest discover -s instruction_tuning/tests -v
python instruction_tuning/audit_synthetic_quality.py
~~~

The adapters reference the pinned base model; tokenizer assets are intentionally not duplicated in every run directory.
