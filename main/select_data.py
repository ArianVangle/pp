import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from data_protocol import normalize, read_rows, write_rows

STAGES = (('synth250',25,45), ('synth500',50,88), ('synth1000',100,155), ('synth2000',200,270))

def get_scores(real, candidates):
    model = TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),min_df=2,sublinear_tf=True)
    x_real = model.fit_transform([row['text'] for row in real])
    x_candidate = model.transform([row['text'] for row in candidates])
    label_fit = LogisticRegression(C=8,max_iter=300).fit(x_real,[r['label'] for r in real])
    ln_probs = label_fit.predict_log_proba(x_candidate)
    indices = {label:idx for idx,label in enumerate(label_fit.classes_)}
    result = []
    for idx, row in enumerate(candidates):
        correct = indices[row['label']]
        other = np.delete(ln_probs[idx],correct).max()
        result.append(float(ln_probs[idx,correct]-other))
    return result

def near_deduplicate(real, pool):
    corpus=[r['text'] for r in (*real,*pool)]
    v=HashingVectorizer(analyzer="char_wb",ngram_range=(3,4),alternate_sign=False,n_features=2**18)
    x=v.transform(corpus)
    # Use a single similarity matrix over the shared pool, irrespective of intent.
    # Omit distant matches and retain only matches against earlier accepted examples.
    nreal=len(real)
    usable=[]
    removed=[]
    kept=np.zeros(len(corpus),dtype=bool)
    kept[:nreal]=True
    for start in range(nreal,len(corpus),128):
        stop=min(start+128,len(corpus))
        similar=(x[start:stop]@x[:stop].T).toarray()
        for i, scores in enumerate(similar):
            idx=start+i
            hits=np.flatnonzero((scores[:idx] >= .96) & kept[:idx])
            if hits.size:
                match=int(hits[np.argmax(scores[hits])])
                row=real[match] if match<nreal else pool[match-nreal]
                removed.append({'id':pool[idx-nreal]['id'],'nearest_id':row['id'],'cosine':float(scores[match])})
            else:
                usable.append(pool[idx-nreal])
                kept[idx]=True
    return usable,removed

def main(args):
    output=args.output
    output.mkdir(parents=True,exist_ok=True)
    for split in ('real500','extras500','validation','test'):
        (output/(split+'.csv')).write_bytes((args.raw/(split+'.csv')).read_bytes())
    real=read_rows(args.raw/'real500.csv')
    candidates=read_rows(args.raw/'candidates.csv')
    labels=sorted({row['label'] for row in real})
    selected=[]
    for stage, per_label, target in STAGES:
        path=output/(stage+'.csv')
        if path.exists():
            selected=read_rows(path)
            continue
        # Use the earliest common generation cutoff sufficient for each class.
        prior=[row['id'] for row in selected]
        options={label:[r for r in candidates if r['label']==label] for label in labels}
        if min(map(len,options.values()))<target:
            print(stage,'waiting for',target,Counter(r['label'] for r in candidates),flush=True)
            break
        first=max(int(options[label][target-1]['round']) for label in labels)
        for stop in range(first, 1+max(int(row['round']) for row in candidates)):
            pool=[r for r in candidates if int(r['round'])<=stop]
            usable, rejected=near_deduplicate(real,pool)
            for label in labels:
                if sum(r['label']==label for r in usable)<per_label:
                    break
            else:
                break
        else:
            print(stage,'waiting for near-deduplicated candidates',flush=True)
            break
        scores=get_scores(real,usable)
        ordered=sorted(zip(usable,scores),key=lambda x:(-x[1],x[0]['id']))
        chosen={r['id'] for r in selected}
        new_lines=[dict(r, score=s, selected_stage=stage) for r,s in ordered if r['id'] not in chosen]
        n_per=Counter(r['label'] for r in selected)
        result=selected[:]
        for r in new_lines:
            if n_per[r['label']]<per_label:
                result.append(r)
                n_per[r['label']]+=1
        assert all(n_per[label]==per_label for label in labels)
        assert set(prior)<=set(r['id'] for r in result)
        assert len({normalize(r['text']) for r in result})==len(result)
        assert all(r['source']=='qwen' for r in result)
        if stage=='synth500':
            rough=[]
            for i,label in enumerate(labels):
                options=[dict(row,score=score,selected_stage='rough500') for row,score in zip(usable,scores) if row['label']==label]
                rough.extend(random.Random(721+i).sample(options,50))
            write_rows(output/'rough500.csv',rough)
        audit=dict(stage=stage, round_cutoff=stop, input=len(pool), near_removed=len(rejected),
                   eligible=dict(Counter(row['label'] for row in usable)),
                   negative_margin=sum(float(r['score'])<0 for r in result),
                   median_margin=float(np.median([float(r['score']) for r in result])))
        if stage=='synth500':
            audit['control_overlap']=len({r['id'] for r in rough}&{r['id'] for r in result})
            audit['rough_negative_margin']=sum(r['score']<0 for r in rough)
        (output/(stage+'_selection.json')).write_text(json.dumps(audit,indent=2))
        write_rows(output/(stage+'_near_rejected.csv'),rejected,('id','nearest_id','cosine'))
        temp=path.with_suffix('.tmp')
        write_rows(temp,result)
        temp.replace(path)
        selected=result
        print(audit,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--raw',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    main(p.parse_args())
