# Instruction-tuning experiment

This directory contains a reproducible synthetic-data instruction-tuning study. See [PROTOCOL.md](PROTOCOL.md) for the planned methodology and [FINAL_RESULTS.md](FINAL_RESULTS.md) for completed runs, held-out metrics, and limitations.

## Review status

The original 24 runs in `runs/` and their outputs were produced before the prompt/answer truncation fix; they are retained as historical artifacts and are not used for corrected primary comparisons. The earlier `data/synthetic_filtered.jsonl` is also retained as a historical artifact and is not used by the corrected runs. The frozen `data/synthetic_clean.jsonl` is the corrected synthetic pool: it was rebuilt from preserved teacher logs and fresh generation, rejects non-string instruction/input/output fields, and excludes normalized prompt overlaps with train, validation, and test data. The corrected design includes `real500`, `synthetic250/500/1000/2000`, and replay controls at 500 and 2,000, each at seeds 42, 43, and 44 (21 adapters total). Conditions and adapters are in `conditions_corrected/` and `runs_corrected/`; full-test outputs are in `evaluations_full_test_corrected/`. The planned human forms remain unfilled, so no human preference or inter-rater result is reported. Legacy AI counts are exploratory and missing judge provenance.

## Contents

- `data/`: pinned-source dataset, prepared splits, preserved raw generation logs, corrected synthetic pool, and manifests.
- `conditions/`: condition-specific training JSONL files.
- `runs/`: historical adapter outputs from the original 24 runs.
- `runs_corrected/`: 21 corrected baseline, synthetic-dose, and replay-control adapters with per-run provenance and metrics.
- `evaluations/`, `evaluations_full_test/`: historical generations from the original pipeline.
- `evaluations_full_test_corrected/`: full 200-prompt outputs for the base model and all corrected adapters, generated at batch size 16 and checked against cache manifests.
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

Run commands from the repository root. The checked-in `synthetic_clean.jsonl` is the frozen synthetic pool used by the corrected runs. To reconstruct a working copy from the preserved teacher logs and top it up if strict validation leaves a shortfall, use the separate `synthetic_rebuilt.jsonl` output:

~~~bash
python instruction_tuning/rebuild_synthetic_from_logs.py
python instruction_tuning/generate_synthetic.py --output instruction_tuning/data/synthetic_rebuilt.jsonl --count 2000 --append --seed 20261204
~~~

For exact rescores and training reproduction, use the frozen pool and saved condition files. Scoring saved CSVs does not load a model or train an adapter:

~~~bash
python instruction_tuning/run_experiment.py --condition-names real500 synthetic250 synthetic500 synthetic1000 synthetic2000 replay500 replay2000 --seeds 42 43 44
python instruction_tuning/evaluate.py --conditions real500 synthetic250 synthetic500 synthetic1000 synthetic2000 replay500 replay2000 --seeds 42 43 44 --limit 0 --batch-size 16
python instruction_tuning/score_automatic.py --evaluations instruction_tuning/evaluations_full_test_corrected --output instruction_tuning/automatic_metrics_corrected.json --systems base real500_42 real500_43 real500_44 synthetic250_42 synthetic250_43 synthetic250_44 synthetic500_42 synthetic500_43 synthetic500_44 synthetic1000_42 synthetic1000_43 synthetic1000_44 synthetic2000_42 synthetic2000_43 synthetic2000_44 replay500_42 replay500_43 replay500_44 replay2000_42 replay2000_43 replay2000_44 --compare synthetic250_42:real500_42 synthetic250_43:real500_43 synthetic250_44:real500_44 synthetic500_42:real500_42 synthetic500_43:real500_43 synthetic500_44:real500_44 synthetic1000_42:real500_42 synthetic1000_43:real500_43 synthetic1000_44:real500_44 synthetic2000_42:real500_42 synthetic2000_43:real500_43 synthetic2000_44:real500_44 synthetic500_42:replay500_42 synthetic500_43:replay500_43 synthetic500_44:replay500_44 synthetic2000_42:replay2000_42 synthetic2000_43:replay2000_43 synthetic2000_44:replay2000_44
~~~

Fresh generation defaults to `data/synthetic_fresh.jsonl` and refuses to overwrite an existing output or raw log unless `--overwrite` is supplied. New outputs, conditions, runs, and evaluation CSVs can be kept separate from the published artifacts:

~~~bash
python instruction_tuning/generate_synthetic.py --output instruction_tuning/data/synthetic_fresh.jsonl --seed 20261204
python instruction_tuning/build_conditions.py --synthetic instruction_tuning/data/synthetic_fresh.jsonl --output instruction_tuning/conditions_fresh
python instruction_tuning/run_experiment.py --conditions instruction_tuning/conditions_fresh --output instruction_tuning/runs_fresh --condition-names real500 synthetic250 synthetic500 synthetic1000 synthetic2000 --seeds 42 43 44
python instruction_tuning/evaluate.py --runs instruction_tuning/runs_fresh --output instruction_tuning/evaluations_fresh --conditions real500 synthetic250 synthetic500 synthetic1000 synthetic2000 --seeds 42 43 44 --limit 0
~~~

Verify source-level checks and run the stratified synthetic-quality audit with:

~~~bash
python -m unittest discover -s instruction_tuning/tests -v
python instruction_tuning/audit_synthetic_quality.py
~~~

The adapters reference the pinned base model; tokenizer assets are intentionally not duplicated in every run directory.
