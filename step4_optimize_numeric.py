"""FishCBIR objective arm: known-source retrieval after controlled augmentation.

No human ratings are used. Original image in the gallery is the ONE known
positive for each transformed query. Measures Hit@1, Recall@5, MRR and rank
against all 1,000 gallery images; not semantic/perceptual similarity accuracy.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import zipfile
from pathlib import Path
import cv2
import numpy as np
from step3_tuning import (ALL,FAMILIES,gallery_rows,connect,load_variant_matrix,
                          feature,calibration,row_distances)
from fishcbir.preprocessing import preprocess
from step4_dual_common import (split_ids,optimize_candidates,make_model_reports,
    write_models,print_final,dump_csv,dump_json)

MODES=('darken','blur','jpeg','shift')


def apply_transform(rgb,mode,original_mask):
    if mode=='darken':
        img=rgb.copy();img[original_mask]=np.rint(img[original_mask].astype(np.float32)*0.74).astype(np.uint8)
        return img
    if mode=='blur':
        out=cv2.GaussianBlur(rgb,(7,7),1.7)
        return np.where(original_mask[:,:,None],out,rgb).astype(np.uint8)
    if mode=='jpeg':
        ok,data=cv2.imencode('.jpg',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,38])
        if not ok:raise ValueError('JPEG augmentation encode failed')
        recovered=cv2.imdecode(data,cv2.IMREAD_COLOR)
        return cv2.cvtColor(recovered,cv2.COLOR_BGR2RGB)
    if mode=='shift':
        return cv2.warpAffine(rgb,np.float32([[1,0,9],[0,1,4]]),
                             (rgb.shape[1],rgb.shape[0]),borderValue=(255,255,255))
    raise ValueError('Unknown augmentation '+mode)


def load_gallery_images(zip_path,gallery,source_ids):
    by_id={image_id:(member,sha) for image_id,member,sha in gallery}
    with zipfile.ZipFile(zip_path) as z:
        for image_id in source_ids:
            member,sha=by_id[image_id];raw=z.read(member)
            if hashlib.sha256(raw).hexdigest()!=sha:raise ValueError('ZIP checksum mismatch: '+image_id)
            bgr=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
            if bgr is None:raise ValueError('Image not decoded: '+image_id)
            yield image_id,cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)


def make_cache_key(a,gallery,source_ids):
    files=[a.db,a.study_db,a.zip]
    info=[(str(p.resolve()),p.stat().st_size,p.stat().st_mtime_ns) for p in files]
    params=dict(files=info,sources=source_ids,augmentations=a.augmentations,variants=list(ALL))
    return hashlib.sha256(json.dumps(params,sort_keys=True).encode()).hexdigest()[:16]


def prepare_numeric(a):
    gallery=gallery_rows(a.db)
    ids=[id for id,_,_ in gallery]
    if a.ids:
        source_ids=[i.strip() for i in a.ids.split(',') if i.strip()]
        if len(source_ids)!=len(set(source_ids)) or not set(source_ids)<=set(ids):
            raise ValueError('Duplicate or unknown image IDs in --ids')
        source_ids=sorted(source_ids)
    else:
        if a.samples>len(ids):raise ValueError('Too many requested images')
        indexes=np.random.default_rng(a.seed).choice(len(ids),a.samples,replace=False)
        source_ids=sorted(ids[int(j)] for j in indexes)
    if len(source_ids)<6:raise ValueError('Choose >=6 source fish to make train/val/test partitions')
    modes=a.augmentations.split(',')
    if len(modes)!=len(set(modes)) or any(m not in MODES for m in modes):
        raise ValueError('Augmentations must be unique and among: '+','.join(MODES))
    a.augmentations=','.join(modes)
    key=make_cache_key(a,gallery,source_ids)
    cached=a.out/f'numeric_distances_{key}.npz'
    if cached.is_file() and not a.rebuild:
        with np.load(cached,allow_pickle=False) as z:
            D=z['distances'];probe_ids=z['probe_ids'].tolist();probe_modes=z['probe_modes'].tolist()
            names=z['variant_names'].tolist();cached_gallery=z['gallery_ids'].tolist()
        if names!=list(ALL) or cached_gallery!=ids:raise RuntimeError('Cache metadata mismatch; run --rebuild')
        print(f'Reused numeric cache: {cached} | probes={len(probe_ids)} | full gallery={len(ids)}')
        return gallery,D,probe_ids,probe_modes
    with connect(a.study_db) as c:
        mats={v.name:load_variant_matrix(c,v,gallery) for v in ALL.values()}
    calibrations={name:calibration(X,ALL[name]) for name,X in mats.items()}
    D=[];probe_ids=[];probe_modes=[]; preview=None
    for pos,(image_id,rgb) in enumerate(load_gallery_images(a.zip,gallery,source_ids),1):
        mask=preprocess(rgb).mask
        for mode in modes:
            augmented=apply_transform(rgb,mode,mask)
            prepared=preprocess(augmented)
            dd=[]
            for v in ALL.values():
                vector=feature(prepared,v)
                sd,scale=calibrations[v.name]
                scores=row_distances(vector,mats[v.name],v,sd)/scale
                if not np.isfinite(scores).all():raise ValueError(f'Nonfinite distances: {image_id} {mode} {v.name}')
                dd.append(np.asarray(scores,dtype=np.float32))
            D.append(np.stack(dd));probe_ids.append(image_id);probe_modes.append(mode)
            if preview is None:preview=(rgb.copy(),augmented.copy(),image_id,mode)
        if pos%5==0 or pos==len(source_ids):
            print(f'Generated numeric probes: {pos}/{len(source_ids)} source fish, {len(D)} augmentations',flush=True)
    D=np.stack(D)  # [n probes, n variants, full gallery]
    a.out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(cached,distances=D,
        probe_ids=np.asarray(probe_ids,dtype='U16'),probe_modes=np.asarray(probe_modes,dtype='U16'),
        variant_names=np.asarray(list(ALL),dtype='U40'),gallery_ids=np.asarray(ids,dtype='U16'))
    if preview is not None:
        source,augmented,image_id,mode=preview
        rgb_pair=np.concatenate((source,augmented),axis=1)
        cv2.imwrite(str(a.out/'augmentation_example.png'),cv2.cvtColor(rgb_pair,cv2.COLOR_RGB2BGR))
    print('Saved reusable distances:',cached)
    return gallery,D,probe_ids,probe_modes


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--db',type=Path,default=Path('data/fish.db'))
    p.add_argument('--study-db',type=Path,default=Path('outputs/step3_tuning/tuning_features.db'))
    p.add_argument('--zip',type=Path,default=Path('../images.zip'))
    p.add_argument('--out',type=Path,default=Path('outputs/step4_optimization/numeric'))
    p.add_argument('--samples',type=int,default=14)
    p.add_argument('--ids',help='Optional comma-separated gallery IDs instead of --samples, e.g. 0000,0187,0334,...')
    p.add_argument('--augmentations',default='darken,blur,jpeg',help='Comma-separated darken,blur,jpeg,shift')
    p.add_argument('--trials',type=int,default=80,help='Optuna trials; 0 = exhaustive only')
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--rebuild',action='store_true',help='Recalculate augmentation distances ignoring cache')
    a=p.parse_args()
    if a.trials<0:p.error('--trials must be >= 0')
    gallery,D,probe_ids,probe_modes=prepare_numeric(a)
    gallery_ids=[id for id,_,_ in gallery]
    if D.shape!=(len(probe_ids),len(ALL),len(gallery)):
        raise RuntimeError('Unexpected numerical cache shape')
    by_variant={name:i for i,name in enumerate(ALL)}
    idx={id:j for j,id in enumerate(gallery_ids)}
    probe_targets=np.asarray([idx[id] for id in probe_ids],dtype=int)
    source_ids=sorted(set(probe_ids));split=split_ids(source_ids,a.seed)
    print('Numerical objective: 0.6 * MRR + 0.4 * Recall@5, exact original source as known match.')
    print('No human scores used. Split by source ID:',{k:len(v) for k,v in split.items()})
    def analyze(conf,w,keys,return_per_probe=False):
        wanted=set(keys)
        chosen=[i for i,id in enumerate(probe_ids) if id in wanted]
        if not chosen: raise ValueError('No numeric probes in split')
        values=[];records=[]
        for i in chosen:
            score=np.zeros(len(gallery),dtype=np.float64)
            for f,variant in conf.items():
                weight=float(w.get(f,0.0))
                if weight:score+=weight*D[i,by_variant[variant]]
            ranking=np.argsort(score,kind='stable')
            rank=int(np.flatnonzero(ranking==probe_targets[i])[0])+1
            records.append(dict(source_image_id=probe_ids[i],augmentation=probe_modes[i],
                                target_rank=rank,top_1_id=gallery_ids[int(ranking[0])],
                                hit_at_1=int(rank==1),recall_at_5=int(rank<=5),
                                mrr=1.0/rank,ndcg_at_5_exact=1.0/np.log2(rank+1) if rank<=5 else 0.0))
        metrics=dict(sources=len(set(probe_ids[i] for i in chosen)),probes=len(chosen),
                     hit_at_1=round(float(np.mean([r['hit_at_1'] for r in records])),6),
                     recall_at_5=round(float(np.mean([r['recall_at_5'] for r in records])),6),
                     mrr=round(float(np.mean([r['mrr'] for r in records])),6),
                     ndcg_at_5_exact=round(float(np.mean([r['ndcg_at_5_exact'] for r in records])),6),
                     mean_source_rank=round(float(np.mean([r['target_rank'] for r in records])),4))
        return 0.6*metrics['mrr']+0.4*metrics['recall_at_5'],metrics,records
    def run(conf,w,keys):
        score,metrics,_=analyze(conf,w,keys)
        return score,metrics
    models,exhaustive,exdetail,trialrows,opdetail=optimize_candidates(run,split,seed=a.seed,trials=a.trials)
    reports=make_model_reports(models,run,split)
    a.out.mkdir(parents=True,exist_ok=True)
    dump_csv(a.out/'exhaustive_255.csv',[
        dict(mask=r['mask'],active_families=';'.join(f for f,w in r['weights'].items() if w>0),family_count=r['groups'],
             train_objective=r['train_score'],weights_json=str(r['weights']))
        for r in exhaustive])
    dump_csv(a.out/'optuna_trials.csv',trialrows,columns=['trial','train_score','dimensions','configs_json','weights_json'])
    dump_csv(a.out/'comparison_by_split.csv',reports)
    per_probe=[]
    for name,(conf,w) in models.items():
        for part,keys in split.items():
            _,_,rec=analyze(conf,w,keys)
            for r in rec:per_probe.append(dict(model=name,split=part,**r))
    dump_csv(a.out/'per_probe.csv',per_probe)
    dump_json(a.out/'quality_notes.json',dict(
        study='CONTROLLED_AUGMENTATION_EXACT_MATCH_BENCHMARK',
        sources=len(source_ids),number_queries=len(probe_ids),gallery_size=len(gallery),
        augmentations=a.augmentations.split(','),
        source_ids=source_ids,
        warning='These numbers measure the ability to retrieve the SAME original image after '+
                'synthetic perturbations. They do NOT measure retrieval of different but visually '+
                'similar fish and should NOT be compared directly to human-rated NDCG. '+
                'Very easy perturbations may saturate Hit@1; stronger augmentations are a separate study.'))
    write_models(a.out,models,
        'Objective identity-retrieval under controlled image transforms; Hit@1, Recall@5, MRR on FULL gallery; no human labels.',
        split,exdetail,opdetail)
    print_final(reports,'NUMERIC / synthetic-known-source')
    print('Saved numeric reports to:',a.out.resolve())

if __name__=='__main__':main()
