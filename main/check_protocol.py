import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from data_protocol import materialize, normalize, read_rows, write_rows

SYNTH=(('synth250',250),('synth500',500),('synth1000',1000),('synth2000',2000),('rough500',500))
SEEDS=(42,43,44)

def main(a):
    names=('real500','extras500','validation','test')
    real={key:read_rows(a.data/(key+'.csv')) for key in names}
    labels=sorted({r['label'] for r in real['real500']})
    assert len(labels)==10
    assert [len(real[k]) for k in names]==[500,500,200,400]
    all_real=[r for rows in real.values() for r in rows]
    assert len({normalize(r['text']) for r in all_real})==len(all_real)
    ids={k:{r['id'] for r in v} for k,v in real.items()}
    assert len(set.union(*ids.values()))==1600
    candidates={r['id']:r for r in read_rows(a.raw/'candidates.csv')}
    assert len({normalize(r['text']) for r in candidates.values()})==len(candidates)
    candidate_texts={normalize(r['text']) for r in candidates.values()}
    assert not candidate_texts.intersection(normalize(r['text']) for r in all_real)
    assert len(candidate_texts)==len(candidates)
    raw=[]
    for line in (a.raw/'generation.jsonl').read_text().splitlines():
        try:
            raw.append(json.loads(line))
        except json.JSONDecodeError:
            if not a.allow_partial:
                raise
    logged={(row['label'],str(row['round'])):row['raw'] for row in raw}
    for r in candidates.values():
        key=(r['label'],r['round'])
        if a.allow_partial and key not in logged:
            continue
        assert r['text'] in logged[key]
    sizes={'baseline':500,'real1000':1000}
    nested=set()
    all_groups={}
    for variant,count in SYNTH:
        file=a.data/(variant+'.csv')
        if not file.exists():
            if a.allow_partial:
                continue
            raise FileNotFoundError(file)
        rows=read_rows(file)
        sizes[variant]=count+500
        assert len(rows)==count
        group={r['id'] for r in rows}
        assert len(group)==count
        for r in rows:
            assert r['source']=='qwen' and (r['text'],r['label'])==(candidates[r['id']]['text'],candidates[r['id']]['label'])
        assert Counter(r['label'] for r in rows)=={label:count//10 for label in labels}
        if variant!='rough500':
            assert nested<=group
            nested=group
        all_groups[variant]=group
    corpus_info={}
    for v, rows in list(real.items()) + [(k,read_rows(a.data/(k+'.csv'))) for k in all_groups]:
        token_counts=[len(normalize(r['text']).split()) for r in rows]
        terms=set()
        total=0
        for r in rows:
            tt=normalize(r['text']).split()
            terms.update(zip(tt,tt[1:]))
            total+=max(len(tt)-1,0)
        corpus_info[v]={'count':len(rows),'mean_words':sum(token_counts)/len(rows),
                        'distinct_bigrams':len(terms),'bigram_instances':total}

    completed=[]
    for variant,n in sizes.items():
        expected=ids['real500']|all_groups.get(variant,set())
        if variant=='real1000':
            expected=expected|ids['extras500']
        for seed in SEEDS:
            folder=a.runs/f'{variant}_{seed}'
            if not (folder/'metrics.json').exists():
                if a.allow_partial:
                    continue
                raise FileNotFoundError(folder)
            row=json.loads((folder/'metrics.json').read_text())
            assert row['train_size']==n and row['training_examples_seen']==2500
            assert row['steps']==125 and row['trainable']>60_000_000
            rows=read_rows(folder/'train_ids.csv')
            assert len(rows)==n and {r['id'] for r in rows}==expected
            assert len(expected)==n
            assert [r['id'] for r in read_rows(folder/'test_predictions.csv')]==[r['id'] for r in real['test']]
            assert [r['id'] for r in read_rows(folder/'validation_predictions.csv')]==[r['id'] for r in real['validation']]
            completed.append((variant,seed))
    if not a.allow_partial:
        assert len(completed)==21
    # Screen possible lexical collisions in the selected synthetic corpus and
    # held-out data after selection. No held-out labels determine selection.
    from sklearn.feature_extraction.text import HashingVectorizer
    import numpy as np
    vec=HashingVectorizer(analyzer='char_wb',ngram_range=(3,4),alternate_sign=False,n_features=2**18)
    heldout=[*real['validation'],*real['test']]
    selected_ids=set().union(*all_groups.values())
    chosen=[candidates[key] for key in sorted(selected_ids)]
    similarities=(vec.transform([r['text'] for r in chosen]) @
                  vec.transform([r['text'] for r in heldout]).T).toarray() if chosen else np.empty((0,len(heldout)))
    possible_near_overlaps=[dict(synthetic_id=chosen[i]['id'],real_id=heldout[j]['id'],
                                 cosine=float(similarities[i,j]))
                            for i,j in np.argwhere(similarities>=.96)]
    res={'candidate_count':len(candidates),'set_statistics':corpus_info,
         'runs_verified':completed,'classes':labels,
         'heldout_lexical_near_matches':possible_near_overlaps}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(res,indent=2,ensure_ascii=False))
    print('Verified',len(completed),'runs and',len(candidates),'Qwen candidates')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--raw',type=Path,required=True)
    p.add_argument('--runs',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--allow-partial',action='store_true')
    main(p.parse_args())
