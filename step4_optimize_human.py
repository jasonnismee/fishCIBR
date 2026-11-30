"""FishCBIR subjective arm: 255 feature subsets + optional Optuna.

Uses human ratings from outputs/human_ratings.csv. Never treats unjudged
candidates as irrelevant. Splits by query key before optimizing; test partition
is not used to select models. Evaluation is still on a judged candidate pool.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from step3_tuning_evaluate import (load_judgments,read_queries_manifest,
                                  prepare_context,score_blended,query_metrics,summary)
from step4_dual_common import (split_ids,optimize_candidates,make_model_reports,
    write_models,print_final,dump_csv,dump_json,stringify_model)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--db',type=Path,default=Path('data/fish.db'))
    p.add_argument('--study-db',type=Path,default=Path('outputs/step3_tuning/tuning_features.db'))
    p.add_argument('--ratings',type=Path,default=Path('outputs/human_ratings.csv'))
    p.add_argument('--pairwise',type=Path,default=Path('outputs/pairwise_preferences.csv'))
    p.add_argument('--manifest',type=Path,default=Path('outputs/external_queries.csv'))
    p.add_argument('--out',type=Path,default=Path('outputs/step4_optimization/human'))
    p.add_argument('--trials',type=int,default=80,help='Optuna trials; 0 = exhaustive only')
    p.add_argument('--seed',type=int,default=2026)
    a=p.parse_args()
    if a.trials<0: p.error('--trials must be >= 0')
    ratings,pairs=load_judgments(a.ratings,a.pairwise)
    ctx=prepare_context(a.db,a.study_db,ratings,pairs,read_queries_manifest(a.manifest))
    valid={k:v for k,v in ctx.items() if len(v['ratings'])>=5}
    ignored=set(ctx)-set(valid)
    print(f'Human study: {len(valid)} queries with >=5 graded candidates; ignored {len(ignored)} queries.')
    print('Training target: mean NDCG@5 on JUDGED POOLS only. A/B is reported separately.')
    if len(valid)<6:
        raise RuntimeError('Need >= 6 judged queries, each with >= 5 scored candidates. '+
                           'Try step3_tuning_visual_rating.py on more query IDs first.')
    split=split_ids(valid.keys(),a.seed)
    print('Split sizes:', {k:len(v) for k,v in split.items()})
    def run(conf,weights,keys):
        ms=[query_metrics(valid[key],score_blended(valid[key],conf,weights)) for key in keys]
        rep=summary(ms)
        value=rep['ndcg_at_5_pool']
        if value is None: return -1.0,rep
        return float(value),rep
    models,exhaustive,exdetail,trialrows,opdetail=optimize_candidates(run,split,seed=a.seed,trials=a.trials)
    reports=make_model_reports(models,run,split)
    a.out.mkdir(parents=True,exist_ok=True)
    dump_csv(a.out/'exhaustive_255.csv',[
        dict(mask=r['mask'],active_families=';'.join(f for f,w in r['weights'].items() if w>0),family_count=r['groups'],
             train_ndcg_at_5_pool=r['train_score'],weights_json=str(r['weights']))
        for r in exhaustive])
    dump_csv(a.out/'optuna_trials.csv',trialrows,columns=['trial','train_score','dimensions','configs_json','weights_json'])
    dump_csv(a.out/'comparison_by_split.csv',reports)
    per_query=[]
    for name,(conf,weights) in models.items():
        for part,keys in split.items():
            for key in keys:
                m=query_metrics(valid[key],score_blended(valid[key],conf,weights))
                per_query.append(dict(model=name,split=part,query_key=key,
                                      ndcg_at_5_pool=m['ndcg'],precision_at_5_pool=m['p5'],
                                      human_mean_at_5_pool=m['mean5'],pairwise_accuracy=m['pairwise'],
                                      decisive_pairs=m['decisive_pairs'],graded=m['rated_candidates']))
    dump_csv(a.out/'per_query.csv',per_query)
    dump_json(a.out/'quality_notes.json',dict(
        study='EXPLORATORY_GALLERY_AS_QUERY',number_queries=len(valid),
        gallery_queries=sum(k.startswith('gallery:') for k in valid),
        external_queries=sum(k.startswith('external:') for k in valid),
        rated_candidate_pairs=sum(len(it['ratings']) for it in valid.values()),
        pairwise_votes=sum(len(it['pairs']) for it in valid.values()),
        omitted_queries=sorted(ignored),
        warning='NDCG@5 is within judged candidate pool; not true full-gallery NDCG. '+
                'Only 14 gallery-as-query examples and A/B votes largely from one query: '+
                'hypothesis generation, not a final perceptual optimum.'))
    write_models(a.out,models,
        'Human graded-pool NDCG@5 optimization. A/B supplementary; all original unjudged gallery candidates excluded from NDCG.',
        split,exdetail,opdetail)
    print_final(reports,'HUMAN / 0-3 ratings')
    print('Saved human reports to:',a.out.resolve())

if __name__=='__main__': main()
