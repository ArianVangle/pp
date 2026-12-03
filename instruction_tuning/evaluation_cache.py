"""Strict cache validation for saved held-out generation CSVs."""
import csv
import json
from pathlib import Path


def is_cache_complete(csv_path, manifest_path, expected_manifest, expected_ids):
    csv_path, manifest_path = Path(csv_path), Path(manifest_path)
    if not csv_path.is_file() or not manifest_path.is_file():
        return False
    try:
        saved = json.loads(manifest_path.read_text(encoding='utf-8'))
        with csv_path.open(encoding='utf-8', newline='') as stream:
            rows = list(csv.DictReader(stream))
    except (OSError, json.JSONDecodeError, csv.Error):
        return False
    ids = [str(row.get('id', '')) for row in rows]
    return (saved == expected_manifest and len(ids) == len(expected_ids)
            and len(set(ids)) == len(ids) and set(ids) == set(map(str, expected_ids)))
