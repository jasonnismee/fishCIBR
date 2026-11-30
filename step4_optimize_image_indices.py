"""FishCBIR label-free IMAGE-INDEX benchmark of visually similar DIFFERENT fish.

Reference is a declared engineering proxy, NOT human ground truth:
  1/3 RGB spatial likeness + 1/3 mask IoU + 1/3 edge-magnitude cosine.
All fish crops are letterboxed to 128x64 after segmentation, retaining aspect.
Query source image is EXCLUDED from the 1,000-image gallery ranking.
Optimizes NDCG@5 to image-index reference + overlap@5, not human ratings.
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
from step3_tuning import (ALL,gallery_rows,connect,load_variant_matrix,
                          calibration,row_distances)
from step4_dual_common import (split_ids,optimize_candidates,make_model_reports,
    write_models,dump_csv,dump_json)

SIZE=(128,64)


def normalize_fish(rgb):
    p=preprocess(rgb);x0,y0,x1,y1=p.bbox
    crop=rgb[y0:y1,x0:x1];mask=p.mask[y0:y1,x0:x1]
    h,w=crop.shape[:2]
    ratio=min((SIZE[0]-8)/w,(SIZE[1]-6)/h)
    nw=max(1,int(round(w*ratio)));nh=max(1,int(round(h*ratio)))
    dest=np.full((SIZE[1],SIZE[0],3),255,np.uint8)
    target=np.zeros((SIZE[1],SIZE[0]),np.uint8)
    x=(SIZE[0]-nw)//2;y=(SIZE[1]-nh)//2
    resized=cv2.resize(crop,(nw,nh),interpolation=cv2.INTER_AREA if ratio<1 else cv2.INTER_LINEAR)
    foreground=cv2.resize(mask.astype(np.uint8),(nw,nh),interpolation=cv2.INTER_NEAREST)>0
    dest[y:y+nh,x:x+nw]=np.where(foreground[:,:,None],resized,255).astype(np.uint8)
    target[y:y+nh,x:x+nw]=foreground.astype(np.uint8)
    gray=cv2.cvtColor(dest,cv2.COLOR_RGB2GRAY)
    gray=cv2.GaussianBlur(gray,(3,3),0)
    gx=cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3)
    gy=cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3)
    edge=cv2.magnitude(gx,gy);edge*=target
    return dest,target,edge.astype(np.float32)


def raw_cache(a,gallery):
    info=[(p.stat().st_size,p.stat().st_mtime_ns) for p in (a.db,a.zip)]
    name=hashlib.sha256(json.dumps(info).encode()).hexdigest()[:16]
    path=a.out/f'image_index_features_{name}.npz'
    if path.exists() and not a.rebuild:
        with np.load(path,allow_pickle=False) as z:
            rgb=z['rgb'];mask=z['mask'];edges=z['edges'];ids=z['ids'].tolist()
        if ids==[id for id,_,_ in gallery]:
            print('Reused normalized fish-image index:',path)
            return rgb,mask,edges
    imgs=[];masks=[];edge_maps=[]
    with zipfile.ZipFile(a.zip) as z:
        for pos,(image_id,member,sha) in enumerate(gallery,1):
            raw=z.read(member)
            if hashlib.sha256(raw).hexdigest()!=sha:raise ValueError('ZIP image checksum mismatch: '+image_id)
            bgr=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
            if bgr is None:raise ValueError('Could not decode image: '+image_id)
            rgb,mask,edge=normalize_fish(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
            imgs.append(rgb);masks.append(mask);edge_maps.append(edge)
            if pos%200==0:print(f'Normalized {pos}/{len(gallery)} images for objective indices',flush=True)
    rgb=np.stack(imgs);mask=np.stack(masks);edges=np.stack(edge_maps)
    a.out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,rgb=rgb,mask=mask,edges=edges,ids=np.asarray([i for i,_,_ in gallery],dtype='U16'))
    print('Saved normalized fish-image index:',path)
    return rgb,mask,edges


def image_index_for_query(rgb,mask,edges,qix):
    query_mask=mask[qix].astype(bool)
    all_masks=mask.astype(bool)
    union=np.logical_or(all_masks,query_mask)
    intersection=np.logical_and(all_masks,query_mask).sum(axis=(1,2))
    union_sz=np.maximum(union.sum(axis=(1,2)),1)
    shape=intersection/union_sz
    # Pixel-based color index on foreground UNION only (white background excluded).
    delta=np.abs(rgb.astype(np.float32)-rgb[qix].astype(np.float32))
    color=1-np.sum(delta*union[:,:,:,None],axis=(1,2,3))/(255.0*3.0*union_sz)
    color=np.clip(color,0,1)
    # Cosine similarity of normalized Sobel edge-magnitude maps.
    flat=edges.reshape(len(edges),-1).astype(np.float64)
    q=flat[qix];dot=flat@q
    norms=np.linalg.norm(flat,axis=1)*max(np.linalg.norm(q),1e-9)
    edge=np.clip(dot/(norms+1e-9),0,1)
    composite=(color+shape+edge)/3
    return composite.astype(np.float32),color,shape,edge


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--db',type=Path,default=Path('data/fish.db'))
    p.add_argument('--study-db',type=Path,default=Path('outputs/step3_tuning/tuning_features.db'))
    p.add_argument('--zip',type=Path,default=Path('../images.zip'))
    p.add_argument('--out',type=Path,default=Path('outputs/step4_optimization/image_indices'))
    p.add_argument('--samples',type=int,default=14)
    p.add_argument('--ids',help='Optional 6+ comma-separated IDs, e.g. 0334,0000,0187,...')
    p.add_argument('--trials',type=int,default=80)
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--rebuild',action='store_true')
    a=p.parse_args()
    gallery=gallery_rows(a.db);ids=[id for id,_,_ in gallery]
    if a.ids:
        qids=sorted(i.strip() for i in a.ids.split(',') if i.strip())
        if len(set(qids))!=len(qids) or not set(qids)<=set(ids):raise ValueError('Duplicated or invalid --ids')
    else:
        if not 6<=a.samples<=len(ids):raise ValueError('Samples must be 6..gallery size')
        qids=sorted(ids[i] for i in np.random.default_rng(a.seed).choice(len(ids),size=a.samples,replace=False))
    if len(qids)<6:raise ValueError('At least 6 queries required')
    a.out.mkdir(parents=True,exist_ok=True)
    rgb,masks,edges=raw_cache(a,gallery)
    index_scores=[];component_scores=[]
    for i in qids:
        overall,color,shape,edge=image_index_for_query(rgb,masks,edges,ids.index(i))
        index_scores.append(overall)
        component_scores.append((color,shape,edge))
    reference=np.stack(index_scores)
    with connect(a.study_db) as c:
        mats={v.name:load_variant_matrix(c,v,gallery) for v in ALL.values()}
    cal={k:calibration(X,ALL[k]) for k,X in mats.items()}
    dists=[]
    for qid in qids:
        qi=ids.index(qid)
        dists.append(np.stack([row_distances(mats[k][qi],mats[k],ALL[k],*cal[k][:1])/cal[k][1]
                               for k in ALL]).astype(np.float32))
    dists=np.stack(dists);idx={id:i for i,id in enumerate(ids)};by_variant={name:i for i,name in enumerate(ALL)}
    qpos={id:i for i,id in enumerate(qids)}
    # Remove exact query image from both the index reference AND candidate retrieval.
    ideal=[];ideal_gains=[]
    for pos,qid in enumerate(qids):
        reference[pos,idx[qid]]=-1.0
        ranked=np.argsort(-reference[pos],kind='stable')[:5]
        ideal.append(set(ranked.tolist()))
        ideal_gains.append(float(sum(float(reference[pos,j])**4/np.log2(k+2) for k,j in enumerate(ranked))))
    def analyze(conf,w,keys,per_query=False):
        rec=[]
        for qid in keys:
            pos=qpos[qid];scores=np.zeros(len(ids),dtype=np.float64)
            for family,variant in conf.items():
                weight=float(w.get(family,0))
                if weight:scores+=weight*dists[pos,by_variant[variant]]
            scores[idx[qid]]=np.inf
            top=np.argsort(scores,kind='stable')[:5]
            img_score=reference[pos,top]
            gain=sum(float(img_score[j])**4/np.log2(j+2) for j in range(5))
            ndcg=gain/ideal_gains[pos] if ideal_gains[pos]>0 else 0.0
            rec.append(dict(query_id=qid,index_ndcg_at_5=float(ndcg),
                            reference_overlap_at_5=len(ideal[pos]&set(top.tolist()))/5,
                            mean_index_at_5=float(np.mean(img_score)),
                            top5_image_ids=';'.join(ids[j] for j in top),
                            rgb_similarity_at_5=float(np.mean(component_scores[pos][0][top])),
                            mask_iou_at_5=float(np.mean(component_scores[pos][1][top])),
                            edge_cosine_at_5=float(np.mean(component_scores[pos][2][top]))))
        avg=lambda key:round(float(np.mean([r[key] for r in rec])),6)
        report=dict(queries=len(keys),index_ndcg_at_5=avg('index_ndcg_at_5'),
                    reference_overlap_at_5=avg('reference_overlap_at_5'),
                    mean_index_at_5=avg('mean_index_at_5'),
                    rgb_similarity_at_5=avg('rgb_similarity_at_5'),
                    mask_iou_at_5=avg('mask_iou_at_5'),
                    edge_cosine_at_5=avg('edge_cosine_at_5'))
        fitness=0.5*report['index_ndcg_at_5']+0.5*report['reference_overlap_at_5']
        return fitness,report,rec
    def run(conf,w,keys):return analyze(conf,w,keys)[:2]
    split=split_ids(qids,a.seed)
    print('Image-index study: fully automatic, query excluded, all 999 other gallery images scored.')
    print('Reference: equal-weight RGB union similarity, shape mask IoU, edge cosine.')
    print('Objective: 0.5*NDCG@5_index + 0.5*reference top5 overlap.')
    print('Query split sizes:', {k:len(v) for k,v in split.items()})
    models,exhaustive,exdetail,trialrows,opdetail=optimize_candidates(run,split,seed=a.seed,trials=a.trials)
    reports=make_model_reports(models,run,split)
    dump_csv(a.out/'exhaustive_255.csv',[
        dict(mask=r['mask'],active_families=';'.join(f for f,w in r['weights'].items() if w>0),family_count=r['groups'],
             train_objective=r['train_score'],weights_json=str(r['weights'])) for r in exhaustive])
    dump_csv(a.out/'optuna_trials.csv',trialrows,columns=['trial','train_score','dimensions','configs_json','weights_json'])
    dump_csv(a.out/'comparison_by_split.csv',reports)
    per=[]
    for name,(conf,w) in models.items():
        for part,keys in split.items():
            for r in analyze(conf,w,keys)[2]: per.append(dict(model=name,split=part,**r))
    dump_csv(a.out/'per_query.csv',per)
    dump_json(a.out/'quality_notes.json',dict(
        reference='UNSUPERVISED_IMAGE_INDEX_PROXY_NOT_HUMAN_GROUND_TRUTH',
        query_ids=qids,full_gallery_count=len(ids),self_match_excluded=True,
        color_metric='1 - mean absolute RGB pixel difference on union of aligned masks /255',
        shape_metric='IoU of foreground masks after preserving aspect and centering fish crop',
        texture_metric='cosine similarity of Sobel edge-magnitude maps',
        reference_formula='(color+shape+edge)/3',
        objective='0.5*NDCG@5 using reference score^4 as gain + 0.5*Top5-overlap with reference',
        warning='Image indices are engineered proxies, not objective truth about human visual '+
                'similarity. Score will favor structures represented by the chosen indices; '+
                'color, mask, edge are not independent of CBIR descriptor families. '+
                'Gallery queries are NOT external held-out queries.'))
    write_models(a.out,models,
        'No human judgments; RGB-union likeness, mask IoU and edge cosine proxy on all 999 other fish per query.',
        split,exdetail,opdetail)
    print('\n=== NUMERIC IMAGE INDICES / HELD-OUT QUERY PARTITION ===')
    for r in reports:
        if r['split']=='test':
            print(f"{r['model']:<16} objective={r['score']:.5f} dims={r['dimensions']:<4} | "
                  f"index_NDCG@5={r['index_ndcg_at_5']:.4f} | "
                  f"Overlap@5={r['reference_overlap_at_5']:.4f} | "
                  f"MeanIndex@5={r['mean_index_at_5']:.4f}")
    print('Index benchmark does NOT establish human-perceptual accuracy.')
    print('Saved separate image-index reports:',a.out.resolve())

if __name__=='__main__':main()
