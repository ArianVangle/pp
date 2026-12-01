import argparse
import json
import re
from collections import Counter
from pathlib import Path

from data_protocol import normalize, partitions, read_rows, write_rows

def classify(line, real_keys, known):
    text=re.sub(r'^\s*(?:[-*•]+|\d+[.)])\s*','',line).strip(' \t"“”')
    norm=normalize(text)
    invalid=re.search(r'https?://|\d{5,}|\S+@\S+|^(?:here are|examples?[: ])',text,re.I)
    if not text:
        return text,'empty'
    if not re.fullmatch(r"[\x20-\x7E’‘–—£€]+",text):
        return text,'unsupported_characters'
    if not 4<=len(text.split())<=24:
        return text,'word_count'
    if not text.endswith(('?', '.', '!')):
        return text,'missing_terminal_punctuation'
    if invalid:
        return text,'service_text_or_sensitive_format'
    if norm in real_keys:
        return text,'same_as_real'
    if norm in known:
        return text,'same_as_earlier_generation'
    return text,'candidate'

def main(a):
    classes,_,real=partitions(a.source)
    known=set()
    round_info=[json.loads(line) for line in (a.raw/'generation.jsonl').read_text().splitlines()]
    annotations=[]
    accepted=[]
    label_counts=Counter()
    for record in round_info:
        label=record['label']
        for line_no,line in enumerate(record['raw'].split('\n'),start=1):
            text,status=classify(line,real,known)
            ident=''
            if status=='candidate':
                key=normalize(text)
                known.add(key)
                label_counts[label]+=1
                ident=f'qwen-{classes.index(label):02}-{label_counts[label]:04}'
                accepted.append((ident,label,text,record['round']))
            annotations.append(dict(round=record['round'],label=label,line=line_no,decision=status,id=ident))
    candidates=read_rows(a.raw/'candidates.csv')
    expected=[(r['id'],r['label'],r['text'],int(r['round'])) for r in candidates]
    assert accepted==expected
    write_rows(a.output,annotations)
    decisions=Counter(r['decision'] for r in annotations)
    a.output.with_suffix('.json').write_text(json.dumps(dict(requests=len(round_info),candidates=len(candidates),
                                                             decisions=decisions),indent=2))
    print(len(round_info),'generator requests and',len(annotations),'decisions verified:',dict(decisions))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--raw',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    main(p.parse_args())
