"""Apply a cue-based screen and the saved single-reviewer decisions."""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'main'))
from data_protocol import read_rows, write_rows

EXPIRY = 'card_about_to_expire'
DELIVERY = 'card_arrival'
CARD = re.compile(r'\bcard\b|\bcards\b',re.I)
DATE = re.compile(r'\bexpir\w+\b|\bvalid (?:until|through|thru)\b',re.I)
SHIP = re.compile(r'\b(?:arriv\w*|deliver\w*|track\w*|ship\w*|dispatch\w*|mail\w*|post\w*|courier|transit|receive\w*)\b',re.I)

def screen(row):
    text=row['text']
    if not CARD.search(text):
        return 'card not explicit'
    if row['label']==EXPIRY:
        if not DATE.search(text):
            return 'expiry not explicit'
        if SHIP.search(text):
            return 'delivery wording overlaps the other intent'
        if re.search(r'(?:already|has|my) expired\b|card expired\b|\bafter expiry\b',text,re.I):
            return 'expiry already past or hypothetical'
    elif row['label']==DELIVERY:
        if not SHIP.search(text):
            return 'delivery not explicit'
        if DATE.search(text):
            return 'expiry wording overlaps the other intent'
    else:
        raise ValueError(row['label'])
    return ''

def main(args):
    protocol=json.loads((HERE/'protocol.json').read_text())
    candidates=read_rows(HERE/'qwen/candidates.csv')
    rejected = {}
    if args.exclusions and args.exclusions.exists():
        rejected = {row['id']:row['reason'] for row in read_rows(args.exclusions)}
        assert set(rejected) <= {row['id'] for row in candidates}
    screened = []
    n = Counter()
    selected=[]
    for row in candidates:
        label=row['label']
        reason=screen(row)
        if reason:
            decision='automatic_reject'
        elif row['id'] in rejected:
            reason=rejected[row['id']]
            decision='review_reject'
        elif n[label]<125:
            decision='selected'
            selected.append(row)
            n[label]+=1
        else:
            decision='reserve'
        screened.append(dict(id=row['id'], label=label, decision=decision, reason=reason))
    if args.preview:
        passing=[r for r in candidates if not screen(r)]
        print('Automatic screen accepted:',Counter(r['label'] for r in passing))
        for label in protocol['pair']:
            print(label)
            for row in [r for r in passing if r['label']==label][:args.limit]:
                print(row['id'],row['text'])
        return
    assert n==dict.fromkeys(protocol['pair'],125), n
    write_rows(HERE/'qwen/screening.csv',screened)
    write_rows(HERE/'data/targeted.csv',selected)
    print(Counter(row['decision'] for row in screened))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview',action='store_true')
    parser.add_argument('--limit',type=int,default=150)
    parser.add_argument('--exclusions',type=Path,default=HERE/'qwen/review_exclusions.csv')
    main(parser.parse_args())
