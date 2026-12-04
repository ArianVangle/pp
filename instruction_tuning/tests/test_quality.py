import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quality import validation_errors


class SyntheticQualityTests(unittest.TestCase):
    def test_flags_repeated_article_and_wrong_requested_list_size(self):
        examples = [
            {'instruction': 'Replace an article', 'input': '', 'output': 'I have an a cat.'},
            {'instruction': 'List three countries that were part of the United Nations.',
             'input': '',
             'output': 'Members included A, B, C, D, E, F, G, H, I, J, K, and L.'},
        ]
        self.assertIn('repeated_indefinite_article', validation_errors(examples[0]))
        self.assertIn('list_count_12_requested_3', validation_errors(examples[1]))

    def test_allows_a_valid_one_word_label(self):
        item = {'instruction': 'Classify the sentiment.', 'input': 'Great.', 'output': 'positive'}
        self.assertEqual(validation_errors(item), [])

    def test_flags_duplicate_list_items(self):
        item = {'instruction': 'List five countries whose capitals start with T.',
                'input': '', 'output': 'Thailand, Turkey, Trinidad and Tobago, Tonga, Thailand'}
        self.assertIn('duplicate_list_items', validation_errors(item))

    def test_flags_near_duplicate_prompt(self):
        item = {'instruction': 'Name three famous bridges in the United States.',
                'input': '', 'output': 'Golden Gate, Brooklyn, Mackinac.'}
        known = ['Name three famous bridges in the United States today.']
        self.assertIn('near_duplicate_prompt', validation_errors(item, known))

    def test_rejects_non_string_fields_instead_of_stringifying_them(self):
        item = {'instruction': 'List three places.', 'input': None,
                'output': ['A', 'B', 'C']}
        errors = validation_errors(item)
        self.assertIn('non_string_input', errors)
        self.assertIn('non_string_output', errors)


if __name__ == '__main__':
    unittest.main()
