"""Shared, leakage-aware optimization utilities for FishCBIR step 4.

Evaluation protocol: training/validation/test split by *query* (human) or
*source image* (numeric augmentation). Test is read for final reporting only.
"""
from __future__ import annotations
import csv
import json
from pathlib import Path
import numpy as np
from step3_tuning import ALL, DEFAULTS, FAMILIES

BASELINE = {f: DEFAULTS[f].name for f in FAMILIES}
CANDIDATE_883 = dict(BASELINE, glcm='glcm_L32_d123', hsv='hsv_12x6x4', spatial='spatial_4x2_8x3x2')


def dump_json(path, data):
    path=Path(path);path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def dump_csv(path, rows, columns=None):
    path=Path(path);path.parent.mkdir(parents=True, exist_ok=True)
    if not rows and not columns:return
    cols=columns or list(rows[0])
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore');w.writeheader();w.writerows(rows)


def split_ids(ids, seed=2026):
    ids=sorted(set(ids));n=len(ids)
    if n<6:raise ValueError('At least 6 independent query/source IDs required for 3-way evaluation.')
    arr=list(ids);np.random.default_rng(seed).shuffle(arr)
    n_test=max(2,round(n*.20));n_val=max(2,round(n*.20))
    if n-n_test-n_val<2:raise ValueError('Too few training queries.')
    return dict(train=sorted(arr[n_test+n_val:]), validation=sorted(arr[n_test:n_test+n_val]), test=sorted(arr[:n_test]))


def weights_from_mask(mask):
    active=[f for j,f in enumerate(FAMILIES) if mask & (1<<j)]
    n=len(active)
    return {f:(1/n if f in active else 0.0) for f in FAMILIES}


def stringify_model(name,config,weights):
    active={f:config[f] for f,w in weights.items() if w>1e-12}
    return dict(name=name,variants=active,weights={f:float(weights[f]) for f in active},
                dimensions=int(sum(ALL[v].dim for v in active.values())),families=len(active))


def random_optuna_pick(trial):
    variants={}
    raw={}
    for f in FAMILIES:
        variants[f]=trial.suggest_categorical('variant_'+f,[v.name for v in ALL.values() if v.family==f])
        include=trial.suggest_categorical('include_'+f,[True,False])
        raw[f]=trial.suggest_float('weight_'+f,0.001,1.0) if include else 0.0
    if not any(w>0 for w in raw.values()):raw['hsv']=1.0
    total=sum(raw.values())
    return variants,{f:w/total for f,w in raw.items()}


def reconstruct_optuna(t):
    variants={f:t.params['variant_'+f] for f in FAMILIES}
    raw={f:(t.params['weight_'+f] if t.params['include_'+f] else 0.0) for f in FAMILIES}
    if not any(w>0 for w in raw.values()):raw['hsv']=1.0
    total=sum(raw.values())
    return variants,{f:w/total for f,w in raw.items()}


def optimize_candidates(run_model, split, seed=2026, trials=80, top_k=20):
    """run_model(config, weights, ids) -> (scalar objective, report dictionary)."""
    all_equal={f:1/len(FAMILIES) for f in FAMILIES}
    models={'baseline_671':(BASELINE,all_equal),'candidate_883':(CANDIDATE_883,all_equal)}
    exhaustive=[]
    for mask in range(1,256):
        w=weights_from_mask(mask)
        sc, metrics=run_model(BASELINE,w,split['train'])
        exhaustive.append(dict(mask=mask,train_score=float(sc),train_metrics=metrics,
                               weights=w,groups=len(w)))
    exhaustive.sort(key=lambda r:(-r['train_score'],r['groups'],r['mask']))
    shortlist=[]
    for r in exhaustive[:min(top_k,len(exhaustive))]:
        score,report=run_model(BASELINE,r['weights'],split['validation'])
        shortlist.append((float(score),r['groups'],r['mask'],r,report))
    shortlist.sort(key=lambda x:(-x[0],x[1],x[2]))
    win=shortlist[0]
    models['exhaustive_255']=(BASELINE,win[3]['weights'])
    selected_detail={'mask':win[2],'train_score':win[3]['train_score'],
                     'validation_score':win[0],'train_metrics':win[3]['train_metrics'],
                     'validation_metrics':win[4]}
    optuna_trials=[];optuna_detail=None
    if trials>0:
        try:import optuna
        except ImportError as exc:raise RuntimeError('Missing Optuna. Install: ..\\.venv\\Scripts\\python.exe -m pip install optuna (or run --trials 0).') from exc
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study=optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=seed))
        def objective(trial):
            config,weights=random_optuna_pick(trial)
            value,_=run_model(config,weights,split['train'])
            return float(value)
        study.optimize(objective,n_trials=trials,show_progress_bar=False)
        complete=[t for t in study.trials if t.value is not None]
        complete.sort(key=lambda t:(-t.value,t.number))
        opt_short=[]
        for t in complete[:min(top_k,len(complete))]:
            config,weights=reconstruct_optuna(t)
            value,rep=run_model(config,weights,split['validation'])
            opt_short.append((float(value),t.number,t,config,weights,rep))
        opt_short.sort(key=lambda x:(-x[0],x[1]))
        if not opt_short:raise RuntimeError('Optuna completed no trials.')
        best=opt_short[0]
        models['optuna_tpe']=(best[3],best[4])
        optuna_detail={'trial':best[1],'train_score':best[2].value,
                       'validation_score':best[0],'validation_metrics':best[5]}
        for t in study.trials:
            if t.value is None:continue
            config,weights=reconstruct_optuna(t)
            optuna_trials.append(dict(trial=t.number,train_score=t.value,
                                      dimensions=stringify_model('temp',config,weights)['dimensions'],
                                      configs_json=json.dumps(config,ensure_ascii=False,sort_keys=True),
                                      weights_json=json.dumps(weights,ensure_ascii=False,sort_keys=True)))
    return models,exhaustive,selected_detail,optuna_trials,optuna_detail


def make_model_reports(models,run_model,split):
    rows=[]
    for name,(conf,weights) in models.items():
        r=stringify_model(name,conf,weights)
        for partition in ('train','validation','test'):
            score,metrics=run_model(conf,weights,split[partition])
            rows.append(dict(model=name,split=partition,score=round(float(score),7),
                             dimensions=r['dimensions'],families=r['families'],**metrics))
    return rows


def write_models(out,models,notes,split,selected_detail,optuna_detail):
    out=Path(out)
    dump_json(out/'selected_models.json',{
        'method_note':notes,'split':split,'models':{
            name:stringify_model(name,conf,w) for name,(conf,w) in models.items()},
        'exhaustive_selection':selected_detail,'optuna_selection':optuna_detail})


def print_final(rows,method):
    print(f'\n=== {method}: HELD-OUT SOURCE/QUERY PARTITION ===')
    for r in rows:
        if r['split']=='test':
            extras=' | '.join(f'{k}={v:.4f}' for k,v in r.items() if k in (
                'ndcg_at_5_pool','precision_at_5_pool','pairwise_accuracy','hit_at_1','recall_at_5','mrr') and isinstance(v,(float,int)))
            print(f"{r['model']:<16} objective={r['score']:.5f} dims={r['dimensions']:<4} | {extras}")
    if method.startswith('HUMAN'):
        print('IMPORTANT: Human NDCG is over JUDGED CANDIDATES only; 14 gallery queries are exploratory.')
    elif 'NUMERIC' in method:
        print('IMPORTANT: Exact-source robustness is NOT visual similarity of different fish.')
