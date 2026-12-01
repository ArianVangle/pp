import argparse
import random
import re
from pathlib import Path

from experiment import norm, read_rows, split_data, write_csv

# Each pattern specifies a situation and an intent. Slots vary concrete details,
# terminology and tone while keeping the same label.
PATTERNS = {
    'Refund_not_showing_up': [
        'My refund was confirmed by {merchant} {when}, but {problem}.',
        'I was promised a refund by {merchant} {when} and {problem}.',
        'Any idea why {problem} after {merchant} sent my refund {when}?',
        'My card refund was issued by {merchant} {when}. Can you check why {problem}?',
        'My refund from {merchant} was processed {when}. {problem_cap}.',
        'Could you trace my refund? {merchant} sent it {when}, but {problem}.',
        'I have proof of a refund from {merchant} dated {when}; {problem}.',
    ],
    'activate_my_card': [
        'My {card} came {when}. How do I {action}?',
        'What should I do to {action} now that my {card} arrived {when}?',
        'Could you explain how to {action}? I got my {card} {when}.',
        'I received my {card} {when} and need to {action}.',
        'Can I {action} myself? The {card} was delivered {when}.',
        'I want to {action} before I use my {card}, which arrived {when}.',
        'Got my {card} {when}. Please tell me how to {action}.',
    ],
    'age_limit': [
        'Can {person} {action} at {age}?',
        'Is {age} old enough for {person} to {action}?',
        'I want to know if {person} can {action} at {age}.',
        'What age do you have to be to {action}? Asking for {person} who is {age}.',
        'Would you let {person} {action} if they are {age}?',
        'Does your minimum age rule allow {person} to {action} at {age}?',
        'Are there age restrictions that stop {person} from being able to {action} at {age}?',
    ],
    'apple_pay_or_google_pay': [
        'Can I add my {card} to {wallet} on my {device}?',
        'How do I link the {card} to {wallet} using a {device}?',
        'Does the {card} support {wallet} on a {device}?',
        'Could you help me set up {wallet} with my {card} on my {device}?',
        'Where do I start if I want to use {wallet} with my {card} from a {device}?',
        'I just got a {device} and want to put my {card} in {wallet}. Is that possible?',
        'Is my {card} eligible for {wallet}? I have a {device}.',
    ],
    'atm_support': [
        'Which ATMs {place} can I use to withdraw {cash} with my {card}?',
        'Can I use any cash machine {place} to take out {cash} with this {card}?',
        'Where {place} is there an ATM that supports my {card} for withdrawals of {cash}?',
        'Does my {card} work at cashpoints {place}? I need to withdraw {cash}.',
        'Is there a list of compatible ATMs {place} for taking out {cash} using this {card}?',
        'I need to withdraw {cash} {place}. What ATMs will accept my {card}?',
        'Can you tell me which cash machines {place} accept my {card} when withdrawing {cash}?',
    ],
    'automatic_top_up': [
        'How do I {action} automatic top-ups when my balance falls below {amount}?',
        'Can I {action} automatic top-ups for my {account} using a {amount} balance threshold?',
        'Where in the app can I {action} the rule for automatic top-ups below {amount}?',
        'I need to {action} auto top-ups on my {account}. The trigger is {amount}.',
        'Could you tell me how to {action} recurring balance top-ups on my {account}?',
        'Is it possible to {action} auto top-up below {amount} for my {account}?',
        'Please explain how to {action} automatic top-ups for my {account} when I am down to {amount}.',
    ],
    'balance_not_updated_after_bank_transfer': [
        'I sent {amount} by bank transfer {when}, but {problem}.',
        'My bank transfer for {amount} left the sending bank {when} and {problem}.',
        'Can you trace the wire I sent {when}? It was for {amount} and {problem}.',
        'I moved {amount} from another bank {when}. {problem_cap}.',
        'Why is it that {problem} after I transferred {amount} into the account {when}?',
        'The other bank confirmed my {amount} transfer {when}, but {problem}.',
        'I transferred {amount} into this account {when}; {problem}. What should I do?',
    ],
    'balance_not_updated_after_cheque_or_cash_deposit': [
        'I made a deposit of {amount} by {form} {when}, but {problem}.',
        'My {form} deposit for {amount} went in {when} and {problem}.',
        'Can you trace the {form} deposit I made {when}? It was for {amount} and {problem}.',
        'I paid {amount} into my account by {form} {when}. {problem_cap}.',
        'Why is it that {problem} after I paid in {amount} by {form} {when}?',
        'I have a receipt for a {form} deposit of {amount} dated {when}, but {problem}.',
        'I added {amount} to this account by {form} {when}; {problem}. What should I do?',
    ],
    'beneficiary_not_allowed': [
        'The app says my {recipient} is not allowed when I {action} {when}.',
        'I tried to {action} {when} and got a message that my {recipient} is blocked.',
        'Why would the app reject my {recipient} as ineligible when I {action}?',
        'Can you explain why my {recipient} is not permitted? I tried to {action} {when}.',
        'I cannot {action} because the app will not allow this {recipient}.',
        'The app marked my {recipient} as unsupported {when}. Is there a way to {action}?',
        'An error says this {recipient} is not allowed. What can I do to {action}?',
    ],
    'cancel_transfer': [
        'Can you {action} the {amount} bank transfer I sent {when}?',
        'I initiated a bank transfer for {amount} {when}. How do I {action} it?',
        'Is there still time to {action} my {amount} transfer? I made it {when}.',
        'Please help me {action} the bank transfer of {amount} that I made {when}.',
        'What do I need to do to {action} the bank transfer I submitted {when}?',
        'I made a mistake and sent {amount} by transfer {when}. Can I {action} it?',
        'The {amount} bank transfer I started {when} should not go through. Can you {action} it?',
    ],
}

WHEN = ['this morning', 'yesterday', 'last night', 'on Monday', 'earlier today', 'two days ago', 'on Friday',
        'over the weekend', 'just now', 'last week']
AMOUNT = ['£15', '€80', '£120', '£35', '€250', '£60', '€45', '£75', '£200', '€130', '£40', '£100']
BALANCE = ['my balance is still the same', 'the credit is missing', 'nothing shows in my account',
           'the funds are not available yet', 'the app still shows my old balance', 'I cannot see the money',
           'my available balance has not changed', 'the money is not showing on my statement']
SLOTS = {
    'Refund_not_showing_up': dict(
        merchant=['the hotel', 'the airline', 'the shop', 'the seller', 'the retailer', 'the online store',
                  'the restaurant', 'the ticket company'],
        when=WHEN,
        problem=['the credit is missing', 'nothing has come back to my card', 'the refund is not on my statement',
                 'I still cannot see it', 'the money never appeared in my balance', 'the app only shows the original charge',
                 'the refunded amount is still missing', 'my balance has not changed']),
    'activate_my_card': dict(
        card=['physical card', 'debit card', 'replacement card', 'new bank card', 'plastic card', 'new card'],
        when=WHEN,
        action=['activate it', 'activate the card in the app', 'get it activated', 'complete my card activation',
                'activate it for purchases', 'activate it before making a payment']),
    'age_limit': dict(
        person=['my child', 'my brother', 'my sister', 'my son', 'my daughter', 'my niece', 'my cousin', 'my nephew'],
        action=['open an account', 'get a debit card', 'sign up for an account', 'qualify for an account',
                'apply for a debit card'],
        age=['13 years old', '14 years old', '15 years old', '16 years old', '17 years old', '18 years old']),
    'apple_pay_or_google_pay': dict(
        card=['debit card', 'physical card', 'new card', 'replacement card', 'bank card', 'virtual card', 'card'],
        wallet_device=[(wallet, device) for wallet, devices in [
            ('Apple Pay', ['new iPhone', 'replacement iPhone', 'second iPhone', 'spare iPhone', 'work iPhone']),
            ('Google Pay', ['Pixel phone', 'Samsung phone', 'second Android phone', 'new phone', 'spare Android phone']),
            ('Google Wallet', ['Pixel phone', 'new Android device', 'Samsung handset', 'new smartphone', 'replacement phone'])
        ] for device in devices]),
    'atm_support': dict(
        card=['debit card', 'bank card', 'new card', 'replacement card', 'physical card'],
        place=['near me', 'abroad', 'in France', 'in town', 'at the airport', 'in London', 'near the station',
               'in Spain', 'in Ireland'],
        cash=['cash', 'pounds', 'local currency', 'banknotes', 'some money']),
    'automatic_top_up': dict(
        action=['enable', 'disable', 'adjust', 'change', 'pause', 'turn off', 'turn on'], amount=AMOUNT,
        account=['main account', 'card balance', 'personal account', 'bank account', 'spending account']),
    'balance_not_updated_after_bank_transfer': dict(amount=AMOUNT, when=WHEN, problem=BALANCE),
    'balance_not_updated_after_cheque_or_cash_deposit': dict(
        amount=AMOUNT, when=WHEN, problem=BALANCE, form=['cash', 'cheque', 'paper check']),
    'beneficiary_not_allowed': dict(
        recipient=['new payee', 'beneficiary', 'recipient', 'saved payee', 'new transfer recipient'],
        action=['send a payment', 'make a transfer', 'add them for bank transfers', 'save them as a payee',
                'send money to them'], when=WHEN),
    'cancel_transfer': dict(
        action=['cancel', 'stop', 'recall', 'undo', 'withdraw the instruction for'], amount=AMOUNT, when=WHEN),
}

# Manual review of the first two generation rounds. IDs below contain
# an ambiguous intent, irrelevant details or malformed/incomplete phrasing.
REJECTED = {
    'Refund_not_showing_up': {1, 3, 6},
    'activate_my_card': {14, 15, 34},
    'age_limit': {5},
    'apple_pay_or_google_pay': {1, 2, 3, 4, 6},
    'atm_support': {7, 12, 13, 18, 21},
    'automatic_top_up': {2, 3, 5, 6, 7, 24, 27},
    'balance_not_updated_after_bank_transfer': {1, 2, 4, 5, 7, 8, 13, 18, 23, 24},
    'balance_not_updated_after_cheque_or_cash_deposit': {1, 3, 4, 5, 6, 8, 11},
    'beneficiary_not_allowed': {1, 3, 6},
    'cancel_transfer': {2},
}

def candidate_ok(text, label):
    if label == 'Refund_not_showing_up':
        return bool(re.search(r'refund|reimburs', text, re.I) and
                    re.search(r'not |n.t |missing|no |still|yet|never', text, re.I))
    if label == 'balance_not_updated_after_bank_transfer':
        return bool(re.search(r'transfer|wire', text, re.I) and re.search(r'not |n.t |missing|no |still|yet|never', text, re.I))
    if label == 'balance_not_updated_after_cheque_or_cash_deposit':
        return bool(re.search(r'deposit|paid in|paid into', text, re.I) and
                    re.search(r'not |n.t |missing|no |still|yet|never', text, re.I))
    if label == 'cancel_transfer':
        return bool(re.search(r'transfer|wire', text, re.I))
    return True

def build(data, qwen_path, out):
    classes, _, seen = split_data(data)
    candidates = read_rows(qwen_path)
    rows = []
    for idx, label in enumerate(classes):
        rng = random.Random(7000 + idx)
        qwen = [row for row in candidates if row['label'] == label and int(row['id'].rsplit('-', 1)[1]) not in REJECTED[label]
                and candidate_ok(row['text'], label)]
        rng.shuffle(qwen)
        for row in qwen[:30]:
            key = norm(row['text'])
            if key not in seen:
                seen.add(key)
                rows.append(dict(**row, source='qwen'))
        initial_count = sum(row['label'] == label for row in rows)
        filled = initial_count
        while filled < 200:
            slots = {key: rng.choice(options) for key, options in SLOTS[label].items()}
            if 'wallet_device' in slots:
                slots['wallet'], slots['device'] = slots.pop('wallet_device')
            if 'problem' in slots:
                slots['problem_cap'] = slots['problem'][0].upper() + slots['problem'][1:]
            text = rng.choice(PATTERNS[label]).format(**slots)
            key = norm(text)
            if key not in seen:
                seen.add(key)
                filled += 1
                rows.append(dict(id=f'template-{label}-{filled:03}', text=text, label=label, source='template'))
        print(f'{label}: {initial_count} Qwen + {200 - initial_count} templates')
    write_csv(out, rows)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--qwen-pool', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    build(args.data, args.qwen_pool, args.output)
