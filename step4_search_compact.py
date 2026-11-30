"""Compact GUI's deterministic search backend, sharing original FishCBIR distances.

Two simultaneous profiles: baseline 671 and (auto-trained 671 | visual 587 | robustness 259).
No feature-vector writes; query is excluded when drawn from gallery.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from step4_baseline import FAMILIES, calibration, distances, load_gallery, make_collage
from step4_search_profiles import fetch_query, read_profiles, write_csv

BASE = {f:1/8 for f in FAMILIES}


def trained_weights(file: Path):
    if not file.is_file():
        raise FileNotFoundError(f'No learned macro weights: {file}\nRun step4_learn_group_weights.py or click \"Tự học tỷ lệ\" first.')
    obj=json.loads(file.read_text(encoding='utf-8'))
    weights=obj.get('family_weights')
    if obj.get('dimensions')!=671 or not isinstance(weights,dict) or set(weights)!=set(FAMILIES):
        raise ValueError('Learned weights JSON has wrong schema/dimensions')
    vals={f:float(weights[f]) for f in FAMILIES}
    if any(not np.isfinite(x) or x<0 for x in vals.values()) or abs(sum(vals.values())-1)>1e-6:
        raise ValueError('Learned weights must be nonnegative and sum to one')
    return vals,obj


def run(a):
    profiles=read_profiles(a.profiles)
    if not a.zip.is_file(): raise FileNotFoundError(f'Missing original ZIP: {a.zip}')
    ids,members,sha_to_ids,matrices=load_gallery(a.db)
    query,qbgr,excluded,origin,suffix=fetch_query(a.query_id,a.query_image,ids,members,sha_to_ids,matrices,a.zip)
    stds,scales=calibration(matrices)
    ds={f:distances(query[f],matrices[f],f,stds[f])/scales[f] for f in FAMILIES}
    modes={'indices_671':{'dimensions':671,'weights':BASE,'kind':'original 8 feature families'}}
    mapping={'visual':'visual_587','robust':'robust_259'}
    if a.compare in ('auto','human','indices'):
        if a.compare=='indices':
            weight_path=a.indices_weights_file
            mode_name='auto_indices_671'
        else:
            weight_path=a.weights_file
            mode_name='auto_human_671'
        w,origin_weights=trained_weights(weight_path)
        modes[mode_name]={'dimensions':671,'weights':w,'kind':'learned 3 macro weights / 8 families',
                          'macro_weights':origin_weights.get('macro_weights',{}),
                          'optimization_source':origin_weights.get('source','unknown')}
    else:
        name=mapping[a.compare]
        modes[name]={'dimensions':profiles[name]['dimensions'],'weights':profiles[name]['weights'],
                     'kind':a.compare}
    a.out.mkdir(parents=True,exist_ok=True)
    idx={image_id:i for i,image_id in enumerate(ids)}
    all_rows=[];per_mode={}
    for name,mode in modes.items():
        total=np.zeros(len(ids),dtype=float)
        for f,w in mode['weights'].items():total+=float(w)*ds[f]
        for image_id in excluded:total[idx[image_id]]=np.inf
        order=np.argsort(total,kind='stable')[:5]
        records=[]
        for rank,i in enumerate(order,1):
            if not np.isfinite(total[i]):raise RuntimeError('Not enough candidate images')
            r={'profile':name,'dimensions':mode['dimensions'],'rank':rank,'image_id':ids[i],
               'distance_total':float(total[i])}
            r.update({f'distance_{f}':float(ds[f][i]) for f in FAMILIES})
            records.append(r);all_rows.append(r)
        per_mode[name]=records
        write_csv(a.out/f'{suffix}_{name}_top5.csv',records)
        if not a.no_png:
            make_collage(qbgr,records,a.zip,members,a.out/f'{suffix}_{name}_top5.png',name)
        print(name, ':', ', '.join(r['image_id'] for r in records),flush=True)
    write_csv(a.out/f'{suffix}_top5_combined.csv',all_rows)
    report={'query_source':origin,'excluded_ids':sorted(excluded),'modes':modes,'calibration_scales':scales,
            'top5':{name:[r['image_id'] for r in rows] for name,rows in per_mode.items()},
            'note':'Distances comparable only within the same model; small judged-pool tests do not prove global similarity.'}
    (a.out/f'{suffix}_comparison.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('SAVED',a.out.resolve(),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    q=p.add_mutually_exclusive_group(required=True)
    q.add_argument('--query-id')
    q.add_argument('--query-image',type=Path)
    p.add_argument('--compare',choices=['indices','human','auto','visual','robust'],default='indices')
    p.add_argument('--db',type=Path,default=Path('data/fish.db'))
    p.add_argument('--zip',type=Path,default=Path('../images.zip'))
    p.add_argument('--profiles',type=Path,default=Path(__file__).resolve().parent/'profiles_step4.json')
    p.add_argument('--weights-file',type=Path,default=Path('outputs/step4_weight_learning/group_weights_optimized.json'))
    p.add_argument('--indices-weights-file',type=Path,default=Path('outputs/step4_weight_learning/group_weights_indices.json'))
    p.add_argument('--out',type=Path,default=Path('outputs/step4_compact'))
    p.add_argument('--no-png',action='store_true')
    a=p.parse_args()
    if a.query_id and (len(a.query_id)!=4 or not a.query_id.isdigit()):p.error('gallery query must be a four-digit ID')
    run(a)

if __name__=='__main__':main()
