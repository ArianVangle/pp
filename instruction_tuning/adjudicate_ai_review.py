"""Override exact duplicate AI comparisons as ties and report provenance limits."""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


def canonical(text):
    return re.sub(r'\s+', ' ', str(text)).strip().casefold()


def read(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def main(args):
    rows = read(args.csv)
    key = {row['item_id']: row for row in read(args.answer_key)} if args.answer_key else {}
    identical = Counter()
    overrides = Counter()
    counts = defaultdict(Counter)
    for row in rows:
        original = (row.get('preferred_raw') or row.get('preferred', '')).strip().upper()
        row['preferred_raw'] = original
        same = canonical(row.get('candidate_A', '')) == canonical(row.get('candidate_B', ''))
        if same:
            identical[row['comparison_code']] += 1
            overrides[row['comparison_code']] += int(original in {'A', 'B'})
            row['preferred'] = 'TIE'
            row['reason'] = 'Candidates were identical after whitespace/case normalization; deterministically assigned TIE.'
            row['decision_adjudication'] = 'exact_duplicate_to_tie'
        else:
            row['decision_adjudication'] = 'original_single_ai_decision_unverified'
        if key:
            answer_key = key[row['item_id']]
            winner = ('tie' if row['preferred'] == 'TIE' else
                      answer_key['variant_A'] if row['preferred'] == 'A' else answer_key['variant_B'])
            counts[row['comparison_code']][winner] += 1
        else:
            counts[row['comparison_code']][row['preferred']] += 1
    fields = list(dict.fromkeys(rows[0])) if rows else []
    with Path(args.csv).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    output = {
        'n_comparisons': len(rows),
        'duplicate_detection': 'Exact candidate strings after whitespace collapse and casefold; every such pair is a tie.',
        'identical_pairs_by_comparison': dict(identical),
        'original_non_tie_votes_overridden_by_duplicate_rule': dict(overrides),
        'preferences_by_comparison': {code: dict(counter) for code, counter in counts.items()},
        'original_judge': {
            'evaluator': 'single AI evaluator',
            'model_id': None, 'prompt': None, 'decoding_settings': None,
            'provenance_note': 'These settings were not saved with the original judgments and cannot be reconstructed reliably.',
        },
        'interpretation': 'Only exact duplicate responses are corrected. Other original decisions were not independently rejudged; all AI preferences remain exploratory and are not human-review results.',
    }
    Path(args.summary).write_text(json.dumps(output, indent=2, ensure_ascii=False) + '\n',
                                  encoding='utf-8')
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', default='instruction_tuning/ai_review/ai_reviewer.csv')
    parser.add_argument('--answer-key', help='Optional private answer key, kept out of version control.')
    parser.add_argument('--summary', default='instruction_tuning/ai_review/ai_review_summary.json')
    main(parser.parse_args())
