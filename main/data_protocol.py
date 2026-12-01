import csv
import random
import re
from collections import defaultdict
from pathlib import Path

DESCRIPTIONS = {
    'Refund_not_showing_up': 'A seller already issued a card refund, but the money is still missing from the account.',
    'activate_my_card': 'How to activate a newly received physical bank card before using it.',
    'apple_pay_or_google_pay': 'How or whether to add the bank card to a mobile wallet, Apple Pay or Google Pay. Exclude errors during top up.',
    'automatic_top_up': 'How to set up, change, or disable automatic balance top-ups. Exclude scheduled bank transfers.',
    'balance_not_updated_after_bank_transfer': 'After making a bank transfer into their own account, the customer cannot see the credit in their balance. Exclude cash and cheques.',
    'balance_not_updated_after_cheque_or_cash_deposit': 'After paying cash or a cheque into their account, the customer cannot see that deposit in their balance. Exclude bank transfers.',
    'beneficiary_not_allowed': 'The app refuses to add or send to a recipient because that beneficiary is not permitted.',
    'cancel_transfer': 'The customer wants to cancel a bank transfer already sent or initiated.',
    'card_about_to_expire': 'The customer asks about replacing their own current bank card because the expiry date is approaching.',
    'card_arrival': 'A physical card has not arrived, or the customer asks for the delivery date or status.',
}

def normalize(text):
    return ' '.join(re.findall(r"[^\W_]+",text.casefold()))

def read_rows(path):
    with Path(path).open(encoding='utf-8', newline='') as source:
        return list(csv.DictReader(source))

def write_rows(path, rows, columns=None):
    with Path(path).open('w', encoding='utf-8', newline='') as target:
        writer = csv.DictWriter(target, fieldnames=columns or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def partitions(data):
    all_text = defaultdict(list)
    for split in ('test','train'):
        for idx, row in enumerate(read_rows(Path(data)/(split+'.csv'))):
            all_text[normalize(row['text'])].append(dict(
                id=f'{split}-{idx}', text=' '.join(row['text'].split()), label=row['category'],
            ))
    cleaned = {'train':defaultdict(list), 'test':defaultdict(list)}
    for rows in all_text.values():
        if len({row['label'] for row in rows}) == 1:
            row = rows[0]
            cleaned[row['id'].partition('-')[0]][row['label']].append(row)
    classes = sorted(label for label, rows in cleaned['train'].items()
                     if len(rows) >= 120 and len(cleaned['test'][label]) >= 30)[:10]
    rng = random.Random(42)
    splits = {key:[] for key in ('real500','extras500','validation','test')}
    # Metadata remains independent of text generation and model fitting.
    for label in classes:
        rows = cleaned['train'][label][:]
        rng.shuffle(rows)
        for key, subset in (('real500', rows[:50]), ('validation', rows[50:70]),
                            ('extras500', rows[70:120]), ('test', cleaned['test'][label])):
            splits[key].extend(subset)
    assert len(classes) == 10 and [len(splits[k]) for k in ('real500','extras500','validation')] == [500,500,200]
    return classes, splits, set(all_text)

def materialize(data, work):
    classes, splits, existing = partitions(data)
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    for split, records in splits.items():
        write_rows(work / (split+'.csv'), records)
    return classes, splits, existing
