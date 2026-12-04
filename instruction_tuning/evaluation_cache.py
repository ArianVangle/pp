"""Strict cache validation for saved held-out generation CSVs."""
import csv
import json
from pathlib import Path

from common import sha256_file


REQUIRED_COLUMNS = {'id', 'condition', 'category', 'instruction', 'input', 'reference', 'response'}

def is_cache_complete(csv_path, manifest_path, expected_manifest, expected_ids):
    csv_path, manifest_path = Path(csv_path), Path(manifest_path)
    if not csv_path.is_file() or not manifest_path.is_file():
        return False
    try:
        saved = json.loads(manifest_path.read_text(encoding='utf-8'))
        with csv_path.open(encoding='utf-8', newline='') as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or not REQUIRED_COLUMNS.issubset(reader.fieldnames):
                return False
            rows = list(reader)
    except (OSError, json.JSONDecodeError, csv.Error):
        return False
    predictions_sha256 = saved.pop('predictions_sha256', None)
    ids = [str(row.get('id', '')) for row in rows]
    return (saved == expected_manifest and isinstance(predictions_sha256, str)
            and predictions_sha256 == sha256_file(csv_path)
            and len(ids) == len(expected_ids)
            and len(set(ids)) == len(ids) and set(ids) == set(map(str, expected_ids)))
