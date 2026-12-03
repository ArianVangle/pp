import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import build_sft_item, encode_prompt_ids


class WordTokenizer:
    eos_token_id = 2

    def __init__(self):
        self.ids = {}

    def __call__(self, text, add_special_tokens=True):
        tokens = text.replace('\n', ' <NL> ').split()
        ids = [self.ids.setdefault(token, len(self.ids) + 10) for token in tokens]
        if add_special_tokens:
            ids.insert(0, 1)
        return {'input_ids': ids}


class TruncationTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = WordTokenizer()

    def test_long_instruction_retains_prefix_and_response_marker(self):
        row = {'instruction': 'KEEP_PREFIX ' + ' '.join(f'word{i}' for i in range(100)),
               'input': 'context ' * 100, 'output': 'done'}
        ids, truncated = encode_prompt_ids(row, self.tokenizer, max_prompt_length=24)
        marker_ids = self.tokenizer('\n\n### Response:\n', add_special_tokens=False)['input_ids']
        prefix_id = self.tokenizer('KEEP_PREFIX', add_special_tokens=False)['input_ids'][0]
        self.assertTrue(truncated)
        self.assertLessEqual(len(ids), 24)
        self.assertEqual(ids[0], 1)
        self.assertIn(prefix_id, ids[:-len(marker_ids)])
        self.assertEqual(ids[-len(marker_ids):], marker_ids)

    def test_long_answer_is_capped_without_losing_prompt_or_eos(self):
        row = {'instruction': 'answer briefly', 'input': '', 'output': ' '.join(f't{i}' for i in range(600))}
        item, stats = build_sft_item(row, self.tokenizer, max_prompt_length=32, max_response_length=12)
        marker_ids = self.tokenizer('\n\n### Response:\n', add_special_tokens=False)['input_ids']
        prompt_length = len(item['labels']) - sum(label != -100 for label in item['labels'])
        self.assertTrue(stats['response_truncated'])
        self.assertGreater(prompt_length, len(marker_ids))
        self.assertEqual(item['input_ids'][prompt_length - len(marker_ids):prompt_length], marker_ids)
        self.assertEqual(item['input_ids'][-1], self.tokenizer.eos_token_id)
        self.assertEqual(sum(label != -100 for label in item['labels']), 12)
        self.assertLessEqual(len(item['input_ids']), 44)


if __name__ == '__main__':
    unittest.main()
