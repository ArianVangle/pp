import sys
import tempfile
import json
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import sha256_jsonl
from annotate_generation_lineage import index_generation_records


class ProvenanceTests(unittest.TestCase):
    def test_jsonl_hash_does_not_depend_on_line_endings(self):
        with tempfile.TemporaryDirectory() as folder:
            lf = Path(folder) / 'lf.jsonl'
            crlf = Path(folder) / 'crlf.jsonl'
            lf.write_bytes(b'{\"b\":2,\"a\":1}\n{\"z\":\"text\"}\n')
            crlf.write_bytes(b'{\"a\":1,\"b\":2}\r\n{\"z\":\"text\"}\r\n')
            self.assertEqual(sha256_jsonl(lf), sha256_jsonl(crlf))

    def test_lineage_matches_the_answer_as_well_as_the_prompt(self):
        prompt = {'instruction': 'Who wrote the book?', 'input': '', 'output': 'A wrong author'}
        correct = {'instruction': 'Who wrote the book?', 'input': '', 'output': 'Correct Author'}
        records = [
            {'request': 59, 'seed': None, 'raw_output': json.dumps([prompt])},
            {'request': 441, 'seed': 20261203, 'raw_output': json.dumps([correct])},
        ]
        index = index_generation_records(records, 'answers.jsonl')
        key = ('who wrote the book', 'correct author')
        self.assertEqual(len(index[key]), 1)
        self.assertEqual(index[key][0]['generation_request'], 441)
        self.assertEqual(index[key][0]['generation_seed'], 20261203)


if __name__ == '__main__':
    unittest.main()
