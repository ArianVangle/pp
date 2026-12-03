import sys
import tempfile
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import sha256_jsonl


class ProvenanceTests(unittest.TestCase):
    def test_jsonl_hash_does_not_depend_on_line_endings(self):
        with tempfile.TemporaryDirectory() as folder:
            lf = Path(folder) / 'lf.jsonl'
            crlf = Path(folder) / 'crlf.jsonl'
            lf.write_bytes(b'{\"b\":2,\"a\":1}\n{\"z\":\"text\"}\n')
            crlf.write_bytes(b'{\"a\":1,\"b\":2}\r\n{\"z\":\"text\"}\r\n')
            self.assertEqual(sha256_jsonl(lf), sha256_jsonl(crlf))


if __name__ == '__main__':
    unittest.main()
