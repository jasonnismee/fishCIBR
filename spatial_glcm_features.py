"""Masked spatial GLCM: same descriptor as prior controlled study."""
import numpy as np
from fishcbir.features import FeatureParameters
GRIDS={'global':(1,1),'2x1':(2,1),'3x1':(3,1),'3x2':(3,2),'4x2':(4,2)} # columns, rows
P=FeatureParameters(); L=P.gray_levels; IX=np.arange(L,dtype=float); DIFF=(IX[:,None]-IX[None,:])**2

def stats(counts):
    m=counts.astype(float);m/=m.sum(axis=(1,2),keepdims=True)
    a=m.sum(axis=2);b=m.sum(axis=1);mi=a@IX;mj=b@IX
    si=np.sqrt(np.sum(a*(IX-mi[:,None])**2,axis=1));sj=np.sqrt(np.sum(b*(IX-mj[:,None])**2,axis=1))
    cov=np.sum(m*(IX[None,:,None]-mi[:,None,None])*(IX[None,None,:]-mj[:,None,None]),axis=(1,2))
    corr=np.divide(cov,si*sj,out=np.ones_like(cov),where=(si>1e-12)&(sj>1e-12))
    ent=-np.sum(m*np.log2(np.where(m>0,m,1)),axis=(1,2))
    return np.stack([np.sum(m*m,axis=(1,2)),np.sum(m*DIFF,axis=(1,2)),np.sum(m/(1+DIFF),axis=(1,2)),corr,ent],axis=1)

def spatial_vectors(prep):
    x0,y0,x1,y1=prep.bbox;q=prep.gray[y0:y1,x0:x1].astype(np.int32)*L//256
    mask=prep.mask[y0:y1,x0:x1];h,w=q.shape
    maps={k:(np.arange(h)[:,None]*ny//h)*nx+np.arange(w)[None,:]*nx//w for k,(nx,ny) in GRIDS.items() if k!='global'}
    out={k:[] for k in GRIDS};missing={k:0 for k in GRIDS}
    for d in P.glcm_distances:
        for dr0,dc0 in P.glcm_offsets_unit:
            dr,dc=dr0*d,dc0*d
            a,b=slice(max(0,-dr),min(h,h-dr)),slice(max(0,-dc),min(w,w-dc))
            c,e=slice(max(0,dr),min(h,h+dr)),slice(max(0,dc),min(w,w+dc))
            valid=mask[a,b]&mask[c,e];pair=q[a,b][valid]*L+q[c,e][valid]
            gc=np.bincount(pair,minlength=L*L).reshape(1,L,L);out['global'].append(stats(gc))
            for k,reg in maps.items():
                n=np.prod(GRIDS[k]);u=reg[a,b][valid];v=reg[c,e][valid];same=u==v
                counts=np.bincount(u[same]*L*L+pair[same],minlength=n*L*L).reshape(n,L,L)
                bad=counts.sum(axis=(1,2))<16;missing[k]+=int(bad.sum());counts[bad]=gc[0]
                out[k].append(stats(counts))
    return {k:np.stack(v,axis=1).reshape(-1).astype(np.float32) for k,v in out.items()},missing

