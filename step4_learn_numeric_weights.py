"""FishCBIR: optimize the 3 color/shape/texture weights against image-index proxy.

No human ratings required. Proxy = equally weighted aligned RGB similarity,
foreground mask IoU, and Sobel edge cosine. This is an engineered metric,
NOT an objective ground truth for perceptual similarity.
Uses full 999-image rankings per gallery query; self is excluded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np

from fishcbir.preprocessing import preprocess
from step4_baseline import FAMILIES,calibration,distances,load_gallery
from step4_learn_group_weights import (BASE_MACRO,GROUPS,family_weights,
    partitions,grid_candidates,write_csv,choose_candidate)

SIZE=(128,64)
DEFAULT_IDS='0000,0042,0106,0187,0248,0334,0372,0481,0573,0634,0742,0851,0917,0964'


def normalize_fish(rgb):
    p=preprocess(rgb)
    x0,y0,x1,y1=p.bbox;crop=rgb[y0:y1,x0:x1];mask=p.mask[y0:y1,x0:x1]
    h,w=crop.shape[:2]
    scale=min((SIZE[0]-8)/w,(SIZE[1]-6)/h)
    nw=max(1,round(w*scale));nh=max(1,round(h*scale))
    canvas=np.full((SIZE[1],SIZE[0],3),255,np.uint8)
    target=np.zeros((SIZE[1],SIZE[0]),np.uint8)
    x=(SIZE[0]-nw)//2;y=(SIZE[1]-nh)//2
    patch=cv2.resize(crop,(nw,nh),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
    fore=cv2.resize(mask.astype(np.uint8),(nw,nh),interpolation=cv2.INTER_NEAREST)>0
    canvas[y:y+nh,x:x+nw]=np.where(fore[:,:,None],patch,255).astype(np.uint8)
    target[y:y+nh,x:x+nw]=fore
    gray=cv2.GaussianBlur(cv2.cvtColor(canvas,cv2.COLOR_RGB2GRAY),(3,3),0)
    dx=cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3)
    dy=cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3)
    edges=cv2.magnitude(dx,dy)*target
    return canvas,target,edges.astype(np.float32)


def image_cache(zip_path,members,out,force=False):
    out.mkdir(parents=True,exist_ok=True)
    digest=hashlib.sha256((str(zip_path.stat().st_size)+str(zip_path.stat().st_mtime_ns)).encode()).hexdigest()[:12]
    target=out/f'numeric_image_index_{digest}.npz'
    ids=sorted(members)
    if target.exists() and not force:
        with np.load(target,allow_pickle=False) as d:
            if d['ids'].tolist()==ids:
                print('Reused image-index cache:',target,flush=True)
                return d['rgb'],d['mask'],d['edge']
    images=[];masks=[];edges=[]
    with zipfile.ZipFile(zip_path) as z:
        for i,image_id in enumerate(ids,1):
            b=cv2.imdecode(np.frombuffer(z.read(members[image_id]),np.uint8),cv2.IMREAD_COLOR)
            if b is None:raise ValueError(f'Invalid image: {image_id}')
            rgb,m,e=normalize_fish(cv2.cvtColor(b,cv2.COLOR_BGR2RGB))
            images.append(rgb);masks.append(m);edges.append(e)
            if i%200==0:print('Normalized',i,'/',len(ids),flush=True)
    arr=np.stack(images);mask=np.stack(masks);edge=np.stack(edges)
    np.savez_compressed(target,ids=np.array(ids),rgb=arr,mask=mask,edge=edge)
    return arr,mask,edge


def image_reference(rgb,mask,edge,qi,edge_flat=None,edge_norm=None):
    all_mask=mask.astype(bool)
    union=np.logical_or(all_mask,all_mask[qi]);u=np.maximum(union.sum((1,2)),1)
    inter=np.logical_and(all_mask,all_mask[qi]).sum((1,2))
    iou=inter/u
    dif=np.abs(rgb.astype(np.float32)-rgb[qi].astype(np.float32))
    color=np.clip(1-(dif*union[:,:,:,None]).sum((1,2,3))/(255*3*u),0,1)
    flat=edge_flat if edge_flat is not None else edge.reshape(len(edge),-1).astype(np.float64)
    norm=edge_norm if edge_norm is not None else np.linalg.norm(flat,axis=1)
    cosine=np.clip((flat@flat[qi])/(norm*np.maximum(norm[qi],1e-9)+1e-9),0,1)
    return np.asarray((color+iou+cosine)/3,dtype=np.float64)


def model_metric(ctx,qs,weights):
    w=np.asarray([weights[g] for g in GROUPS],dtype=np.float64)
    scores=[]
    for q in qs:
        D,reference,ideal,ideal_dcg=ctx[q]
        ranked=np.argsort(w@D,kind='stable')[:5]
        ndcg=float(sum(float(reference[i])**4/np.log2(k+2) for k,i in enumerate(ranked))/ideal_dcg)
        overlap=len(set(ranked)&ideal)/5
        scores.append(.5*ndcg+.5*overlap)
    return float(np.mean(scores))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--db',type=Path,default=Path('data/fish.db'))
    p.add_argument('--zip',type=Path,default=Path('../images.zip'))
    p.add_argument('--out',type=Path,default=Path('outputs/step4_weight_learning'))
    p.add_argument('--ids',default=DEFAULT_IDS,help='14 comma-separated gallery query IDs')
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--trials',type=int,default=60)
    p.add_argument('--step',type=float,default=.05)
    p.add_argument('--top-k',type=int,default=25)
    p.add_argument('--rebuild-cache',action='store_true')
    a=p.parse_args()
    if not a.zip.is_file():p.error(f'No images ZIP: {a.zip}')
    ids,members,_,Xs=load_gallery(a.db)
    idmap={v:i for i,v in enumerate(ids)}
    queries=[v.strip() for v in a.ids.split(',') if v.strip()]
    if len(set(queries))!=len(queries) or len(queries)<9 or set(queries)-set(ids):
        p.error('Need >=9 unique gallery image IDs known to fish.db')
    rgb,masks,edges=image_cache(a.zip,members,a.out,a.rebuild_cache)
    print('Calibrating 8 baseline descriptors...',flush=True)
    stds,scales=calibration(Xs)
    flat=edges.reshape(len(edges),-1).astype(np.float64)
    norms=np.linalg.norm(flat,axis=1)
    ctx={}
    for q in queries:
        qi=idmap[q]
        reference=image_reference(rgb,masks,edges,qi,flat,norms)
        reference[qi]=-1
        order_ref=np.argsort(-reference,kind='stable')[:5]
        ideal_dcg=sum(float(reference[j])**4/np.log2(k+2) for k,j in enumerate(order_ref))
        if ideal_dcg<=0:raise ValueError('Invalid image-index reference')
        distances3=np.stack([np.mean([distances(Xs[f][qi],Xs[f],f,stds[f])/scales[f] for f in fs],axis=0)
                             for fs in GROUPS.values()])
        distances3[:,qi]=np.inf
        ctx[q]=(distances3,reference,set(order_ref),ideal_dcg)
    split=partitions(ctx.keys(),a.seed)
    def scorer(name,w):
        return dict(method=name,weights=w,
                    train_ndcg=model_metric(ctx,split['train'],w),
                    validation_ndcg=model_metric(ctx,split['validation'],w))
    base=scorer('baseline_671',BASE_MACRO.copy())
    grid=sorted((scorer('grid',w) for w in grid_candidates(a.step)),key=lambda r:(-r['train_ndcg'],sum(abs(r['weights'][g]-BASE_MACRO[g]) for g in GROUPS)))
    cand=[base]+grid[:a.top_k]
    trials=[]
    if a.trials:
        try:
            import optuna
            optuna.logging.set_verbosity(optuna.logging.WARNING)
            study=optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=a.seed))
            def objective(t):
                raw=np.asarray([t.suggest_float(g,.001,1,log=True) for g in GROUPS])
                vals=.1+.7*raw/raw.sum()
                return model_metric(ctx,split['train'],dict(zip(GROUPS,vals)))
            study.optimize(objective,n_trials=a.trials)
            complete=sorted((t for t in study.trials if t.value is not None),key=lambda t:-t.value)
            for t in complete:
                raw=np.asarray([t.params[g] for g in GROUPS]);v=.1+.7*raw/raw.sum()
                w=dict(zip(GROUPS,map(float,v)))
                trials.append(dict(trial=t.number,train_score=t.value,**w))
            cand += [scorer('optuna',dict(zip(GROUPS,map(float,.1+.7*np.asarray([t.params[g] for g in GROUPS])/sum(t.params[g] for g in GROUPS))))) for t in complete[:a.top_k]]
        except ImportError:print('Optuna unavailable, used Grid Search only.')
    picked,reason=choose_candidate(cand,base)
    report={'format_version':1,'source':'image_indices_rgb_mask_edge','method':picked['method'],'dimensions':671,
            'macro_weights':picked['weights'],'family_weights':family_weights(picked['weights']),
            'metric':'0.5*IndexNDCG@5 + 0.5*ReferenceTop5Overlap',
            'metrics':{'baseline':{'train':base['train_ndcg'],'validation':base['validation_ndcg'],
                                   'test':model_metric(ctx,split['test'],BASE_MACRO)},
                       'selected':{'train':picked['train_ndcg'],'validation':picked['validation_ndcg'],
                                   'test':model_metric(ctx,split['test'],picked['weights'])}},
            'query_split':split,'selection_reason':reason,
            'warning':'Engineered image-index reference, NOT objective visual truth. Queries belong to 1000-image gallery; test IDs may have been seen in earlier project runs.'}
    a.out.mkdir(parents=True,exist_ok=True)
    target=a.out/'group_weights_indices.json'
    target.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    write_csv(a.out/'numeric_grid_candidates.csv',[
        dict(rank=i+1,train_score=r['train_ndcg'],validation_score=r['validation_ndcg'],**r['weights']) for i,r in enumerate(grid)],
        ['rank','train_score','validation_score','color','shape','texture'])
    if trials:write_csv(a.out/'numeric_optuna_trials.csv',trials,['trial','train_score','color','shape','texture'])
    print('BASELINE GROUP WEIGHTS:',BASE_MACRO,'validation=',round(base['validation_ndcg'],5))
    print('SELECTED GROUP WEIGHTS:',picked['weights'],'validation=',round(picked['validation_ndcg'],5))
    print('TEST METRIC baseline=',round(report['metrics']['baseline']['test'],5),
          'selected=',round(report['metrics']['selected']['test'],5))
    print(reason)
    print('SAVED:',target)
    print('CAUTION: Numeric indices are engineered proxies, not independent visual truth.')

if __name__=='__main__':main()
