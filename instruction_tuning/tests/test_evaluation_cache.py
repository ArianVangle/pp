import csv
import json
import sys
import tempfile
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation_cache import is_cache_complete


class EvaluationCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.csv_path = self.root / 'answers.csv'
        self.manifest_path = self.root / 'answers.csv.meta.json'
        self.manifest = {'n_examples': 200, 'max_new_tokens': 192}

    def write_rows(self, ids):
        with self.csv_path.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['id', 'response'])
            writer.writeheader()
            writer.writerows({'id': value, 'response': 'answer'} for value in ids)
        self.manifest_path.write_text(json.dumps(self.manifest), encoding='utf-8')

    def test_incomplete_50_row_cache_is_rejected_for_200_prompts(self):
        expected = [f'id-{i}' for i in range(200)]
        self.write_rows(expected[:50])
        self.assertFalse(is_cache_complete(self.csv_path, self.manifest_path,
                                           self.manifest, expected))

    def test_complete_cache_with_exact_ids_is_accepted(self):
        expected = [f'id-{i}' for i in range(200)]
        self.write_rows(expected)
        self.assertTrue(is_cache_complete(self.csv_path, self.manifest_path,
                                          self.manifest, expected))

    def test_duplicate_or_stale_ids_are_rejected(self):
        expected = [f'id-{i}' for i in range(3)]
        self.write_rows(['id-0', 'id-1', 'id-1'])
        self.assertFalse(is_cache_complete(self.csv_path, self.manifest_path,
                                           self.manifest, expected))
        self.write_rows(['id-0', 'id-1', 'other'])
        self.assertFalse(is_cache_complete(self.csv_path, self.manifest_path,
                                           self.manifest, expected))


if __name__ == '__main__':
    unittest.main()
