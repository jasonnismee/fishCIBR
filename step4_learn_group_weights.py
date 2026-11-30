"""FishCBIR: learn 3 macro weights (color/shape/texture) using human-rated pools.

Only original 671-dim descriptors are used. Each family within a macro group
receives an equal share of its macro weight. The exact original baseline is:
  color=.375, shape=.375, texture=.25 (8 feature families at 1/8).

Selection is train/validation by QUERY; test is only reported, never selected on.
Judged-pool NDCG is NOT full-gallery retrieval accuracy.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from collections import defaultdict

import numpy as np

from step4_baseline import FAMILIES, calibration, distances, load_gallery

GROUPS = {
    'color': ('hsv', 'moments', 'spatial'),
    'shape': ('geometry', 'contour', 'fourier'),
    'texture': ('glcm', 'lbp'),
}
BASE_MACRO = {'color': .375, 'shape': .375, 'texture': .25}


def family_weights(macro):
    out = {f:0.0 for f in FAMILIES}
    for group, families in GROUPS.items():
        for f in families: out[f] = float(macro[group]) / len(families)
    assert abs(sum(out.values())-1)<1e-7
    return out


def ndcg5(ratings, ranked_indices):
    vals = np.asarray(ratings, dtype=np.int32)
    if len(vals)<5: raise ValueError('At least five judged results are required')
    discounts = 1.0/np.log2(np.arange(2,7))
    gains = 2.0**vals-1.0
    ideal = np.sort(gains)[::-1][:5]
    denom = float(ideal @ discounts)
    if denom<=0: return 0.0
    return float(gains[ranked_indices[:5]]@discounts/denom)


def read_ratings(path, annotator, gallery_ids):
    if not path.is_file(): raise FileNotFoundError(f'Cannot find rated data: {path}')
    judgments = defaultdict(dict)
    with path.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            if r.get('annotator','').strip()!=annotator:continue
            key=r.get('query_key','').strip()
            cand=r.get('candidate_image_id','').strip()
            rate=r.get('rating','').strip()
            if not key.startswith('gallery:') or cand not in gallery_ids or rate not in ('0','1','2','3'):
                continue
            qid=key.split(':',1)[1]
            if qid not in gallery_ids or qid==cand: continue
            judgments[qid][cand]=int(rate)  # last annotation wins
    return {q:rs for q,rs in judgments.items() if len(rs)>=5}


def partitions(ids, seed):
    arr=sorted(set(ids))
    if len(arr)<9:
        raise ValueError('Need >=9 queries each with >=5 rated candidates; otherwise ratio fitting is unreliable.')
    rng=np.random.default_rng(seed)
    rng.shuffle(arr)
    ntest=max(2,round(len(arr)*.2));nval=max(2,round(len(arr)*.2))
    return {'train': sorted(arr[ntest+nval:]),'validation':sorted(arr[ntest:ntest+nval]),'test':sorted(arr[:ntest])}


def calculate_inputs(db, judgments):
    ids,_,_,Xs=load_gallery(db)
    idx={v:i for i,v in enumerate(ids)}
    print('Calibrating 8 feature groups against the original gallery...',flush=True)
    stds, scales=calibration(Xs)
    contexts={}
    for qid,ratings in judgments.items():
        rows=sorted(ratings)
        indices=np.asarray([idx[k] for k in rows],dtype=np.int32)
        labels=np.asarray([ratings[k] for k in rows],dtype=np.int32)
        qi=idx[qid]
        familyD={f:distances(Xs[f][qi],Xs[f][indices],f,stds[f])/scales[f] for f in FAMILIES}
        macroD=np.stack([np.mean([familyD[f] for f in fams],axis=0) for fams in GROUPS.values()],axis=0)
        contexts[qid]=(macroD,labels)
    return contexts


def mean_ndcg(ctx, qs, weights):
    if not qs: return None
    w=np.asarray([weights[g] for g in GROUPS],dtype=np.float64)
    scores=[]
    for q in qs:
        group_d,ratings=ctx[q]
        total=w @ group_d
        order=np.argsort(total,kind='stable')
        scores.append(ndcg5(ratings,order))
    return float(np.mean(scores))


def grid_candidates(step):
    n=round(1/step)
    if abs(n*step-1)>1e-8: raise ValueError('--step must divide 1, e.g. .05 or .025')
    min_units=math.ceil(.1/step-1e-10)
    for a in range(min_units,n-2*min_units+1):
        for b in range(min_units,n-a-min_units+1):
            c=n-a-b
            yield {'color':a/n,'shape':b/n,'texture':c/n}


def candidate(name,weights,ctx,split):
    return {'method':name,'weights':weights,
            'train_ndcg':mean_ndcg(ctx,split['train'],weights),
            'validation_ndcg':mean_ndcg(ctx,split['validation'],weights)}


def choose_candidate(rows, baseline):
    # Prefer validation performance but mildly regularize toward baseline; avoid
    # severe reweighting when tiny 2-3 query validation splits have tied scores.
    def key(r):
        delta=sum(abs(r['weights'][g]-BASE_MACRO[g]) for g in GROUPS)
        return (r['validation_ndcg']-.012*delta, r['validation_ndcg'], -delta, r['train_ndcg'])
    best=max(rows,key=key)
    # Require meaningful observed improvement vs. baseline before promoting.
    if best['validation_ndcg'] < baseline['validation_ndcg']+.01:
        return baseline, 'No >=0.01 validation NDCG improvement; retained original 671 weights.'
    return best,'Selected by train shortlist and validation NDCG (small-sample exploratory).'


def write_csv(path,rows,fieldnames):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.DictWriter(f,fieldnames=fieldnames);wr.writeheader()
        wr.writerows(rows)


def main():
    p=argparse.ArgumentParser(description='Learn a 3-class weight ratio for original 671-dim FishCBIR features')
    p.add_argument('--db',type=Path,default=Path('data/fish.db'))
    p.add_argument('--ratings',type=Path,default=Path('outputs/human_ratings.csv'))
    p.add_argument('--annotator',default='judge01')
    p.add_argument('--out',type=Path,default=Path('outputs/step4_weight_learning'))
    p.add_argument('--step',type=float,default=.05,help='Simplex grid step; 0.05=coarse search')
    p.add_argument('--trials',type=int,default=60,help='Optional Optuna TPE trials; use 0 to disable')
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--top-k',type=int,default=25)
    a=p.parse_args()
    if a.trials<0 or a.top_k<1:p.error('Trials must be >=0; top-k must be positive')
    ids,_,_,_=load_gallery(a.db)
    judgments=read_ratings(a.ratings,a.annotator,set(ids))
    if len(judgments)<9:
        p.error(f'Only {len(judgments)} usable gallery queries with >=5 ratings from {a.annotator}. Need at least 9.')
    ctx=calculate_inputs(a.db,judgments)
    split=partitions(ctx,a.seed)
    print('Ratings:',len(ctx),'queries; split:',{k:len(v) for k,v in split.items()},flush=True)
    baseline=candidate('baseline_671',BASE_MACRO.copy(),ctx,split)
    gr=[]
    for weights in grid_candidates(a.step):
        sc=candidate('grid',weights,ctx,split)
        gr.append(sc)
    # Select a shortlist only by train, then use validation to choose.
    gr=sorted(gr,key=lambda r:(-r['train_ndcg'],
        sum(abs(r['weights'][g]-BASE_MACRO[g]) for g in GROUPS)))
    val_grid=gr[:a.top_k]
    prospects=[baseline]+val_grid
    trials=[]
    if a.trials:
        try:
            import optuna
            optuna.logging.set_verbosity(optuna.logging.WARNING)
            study=optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=a.seed))
            def objective(t):
                raw=np.asarray([t.suggest_float(g,0.001,1.0,log=True) for g in GROUPS],dtype=float)
                raw=raw/raw.sum()
                vals=.1+.7*raw
                weights=dict(zip(GROUPS,vals))
                return mean_ndcg(ctx,split['train'],weights)
            study.optimize(objective,n_trials=a.trials)
            complete=sorted([t for t in study.trials if t.value is not None],key=lambda t:-t.value)
            for t in complete:
                raw=np.asarray([t.params[g] for g in GROUPS],dtype=float)
                w=.1+.7*raw/raw.sum()
                weights=dict(zip(GROUPS,map(float,w)))
                trials.append({'trial':t.number,'train_ndcg':t.value,**weights})
            prospects += [candidate('optuna',dict(zip(GROUPS,map(float,.1+.7*np.asarray([t.params[g] for g in GROUPS])/sum(t.params[g] for g in GROUPS)))),ctx,split) for t in complete[:a.top_k]]
        except ImportError:
            print('Optuna not installed: using Grid Search only; install: python -m pip install optuna',flush=True)
    selected,reason=choose_candidate(prospects,baseline)
    out=a.out;out.mkdir(parents=True,exist_ok=True)
    data={'format_version':1,'method':selected['method'],'source':'human_ratings.csv',
          'annotator':a.annotator,'dimensions':671,
          'macro_weights':selected['weights'],
          'family_weights':family_weights(selected['weights']),
          'metrics':{'baseline':{**{k:baseline[k] for k in ('train_ndcg','validation_ndcg')},'test_ndcg':mean_ndcg(ctx,split['test'],BASE_MACRO)},
                     'selected':{**{k:selected[k] for k in ('train_ndcg','validation_ndcg')},'test_ndcg':mean_ndcg(ctx,split['test'],selected['weights'])}},
          'query_split':split,'selection_reason':reason,
          'warning':'Exploratory 14 gallery-as-query study; NDCG measured ONLY within judged pools. Test split has been seen in previous project runs, so it is not fresh external validation.'}
    (out/'group_weights_optimized.json').write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf-8')
    write_csv(out/'grid_candidates.csv',[{'rank':i+1,'train_ndcg':r['train_ndcg'],'validation_ndcg':r['validation_ndcg'],**r['weights']} for i,r in enumerate(gr)],
              ['rank','train_ndcg','validation_ndcg','color','shape','texture'])
    if trials:write_csv(out/'optuna_trials.csv',trials,['trial','train_ndcg','color','shape','texture'])
    print('\nBASELINE:',{k:round(v,4) for k,v in BASE_MACRO.items()},
          'validation=',round(baseline['validation_ndcg'],6),flush=True)
    print('LEARNED: ',{k:round(v,4) for k,v in selected['weights'].items()},
          'validation=',round(selected['validation_ndcg'],6),flush=True)
    print('Test-only comparison: baseline=',round(data['metrics']['baseline']['test_ndcg'],6),
          'learned=',round(data['metrics']['selected']['test_ndcg'],6),flush=True)
    print(reason)
    print('SAVED:',out/'group_weights_optimized.json',flush=True)
    print('CAUTION: This is an estimate from human-rated candidate pools, not an objectively optimal weight ratio.')

if __name__=='__main__': main()
