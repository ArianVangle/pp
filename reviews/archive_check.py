"""Check historical point estimates using saved predictions from the supplied original ZIP."""
import argparse
import csv
import io
import json
from collections import Counter
from zipfile import ZipFile

import numpy as np
from sklearn.metrics import f1_score

from prepare import RESULTS, write_json


def check(path):
    with ZipFile(path) as z:
        prefix = "banking77_final_project/"

        def rows(name):
            with z.open(prefix + name) as fp:
                return list(csv.DictReader(io.TextIOWrapper(fp, encoding="utf-8")))

        metrics = rows("main/analysis/metrics.csv")
        discrepancies = []
        for row in metrics:
            folder = "main/runs/" + row["config"] + "_" + row["seed"] + "/"
            test = rows(folder + "test_predictions.csv")
            val = rows(folder + "validation_predictions.csv")
            assert len(test) == 400 and len(val) == 200
            f1 = f1_score([r["target"] for r in test], [r["prediction"] for r in test], average="macro")
            loss = np.mean([float(r["loss"]) for r in val])
            discrepancies.extend([abs(f1 - float(row["macro_f1"])), abs(loss - float(row["validation_loss"]))])
        assert len(metrics) == 21 and max(discrepancies) < 1e-6
        original = {}
        for name in ["intervals", "paired_intervals", "main_family_intervals", "compute_summary"]:
            original[name] = rows(f"main/analysis/{name}.csv")
        original["audited_labels"] = json.loads(z.read(prefix + "main/analysis/semantic_audit.json"))
        original["followup_sources"] = dict(Counter(r["source"] for r in rows("followup/rerun/synthetic.csv")))
        original["followup_paired"] = rows("followup/rerun/paired_contrasts.csv")
        original["runs_checked"] = len(metrics)
        original["max_abs_difference"] = float(max(discrepancies))
        write_json(RESULTS / "original_banking.json", original)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    check(parser.parse_args().archive)
