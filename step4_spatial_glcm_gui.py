"""FishCBIR spatial GLCM comparison GUI and CLI. Never writes the original DB."""
from __future__ import annotations
import argparse, csv, hashlib, json, sqlite3, time, zipfile
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageTk, ImageDraw
from fishcbir.preprocessing import preprocess
from fishcbir.features import FeatureParameters, extract
from step4_baseline import load_gallery, calibration, distances
from spatial_glcm_features import GRIDS, spatial_vectors

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs'/'spatial_glcm_gui'
GROUPS={'color':('hsv','moments','spatial'),'shape':('geometry','contour','fourier'),'texture':('glcm','lbp')}

def default_zip():
    return next((p for p in (ROOT/'images.zip',ROOT.parent/'images.zip') if p.is_file() and zipfile.is_zipfile(p)),ROOT/'images.zip')

def git_blob(path):
    raw=path.read_bytes(); return hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()

def resize_rgb(rgb):
    h,w=rgb.shape[:2]; s=min(640/w,320/h); nw,nh=max(1,round(w*s)),max(1,round(h*s))
    im=cv2.resize(rgb,(nw,nh),interpolation=cv2.INTER_AREA if s<1 else cv2.INTER_LINEAR)
    a=np.full((320,640,3),255,np.uint8); x,y=(640-nw)//2,(320-nh)//2; a[y:y+nh,x:x+nw]=im
    return a

def decode(raw):
    bgr=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
    if bgr is None: raise ValueError('Cannot decode image')
    return cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)

class Search:
    def __init__(self,db,archive):
        self.archive=Path(archive); db=Path(db)
        if not zipfile.is_zipfile(self.archive): raise ValueError(f'Invalid images.zip (check git lfs pull): {self.archive}')
        self.ids,self.members,self.sha_ids,self.base=load_gallery(db); self.idx={i:j for j,i in enumerate(self.ids)}
        manifest=json.loads((ROOT/'spatial_glcm_manifest.json').read_text())
        with sqlite3.connect(str(db)) as c:
            rows=c.execute('SELECT image_id,zip_member,sha256 FROM images ORDER BY image_id').fetchall()
        sig=hashlib.sha256(json.dumps(rows,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
        if sig!=manifest['gallery_signature']: raise ValueError('Gallery differs from supplied spatial GLCM cache; regenerate vectors before using.')
        for filename,key in [('features.py','features_sha1'),('preprocessing.py','preprocessing_sha1')]:
            # Git on Windows may use CRLF; canonicalize line endings before comparison.
            raw=(ROOT/'fishcbir'/filename).read_bytes().replace(b'\r\n',b'\n')
            if hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()!=manifest[key]: raise ValueError(f'Incompatible source: {filename}. Use commit 292ee9bf or regenerate cache.')
        with self.archive.open('rb') as f:
            digest=hashlib.file_digest(f,'sha256').hexdigest()
        if digest!=manifest['archive_sha256']: raise ValueError('images.zip differs from the original archive; use the matching dataset.')
        with np.load(ROOT/'spatial_glcm_vectors.npz',allow_pickle=False) as data:
            if data['ids'].tolist()!=self.ids: raise ValueError('Spatial vector IDs mismatch')
            self.vec={k:data[k].astype(float) for k in GRIDS}
        for k,(nx,ny) in GRIDS.items():
            if self.vec[k].shape!=(len(self.ids),40*nx*ny) or not np.isfinite(self.vec[k]).all(): raise ValueError('Invalid cached vectors: '+k)
        if not np.allclose(self.vec['global'],self.base['glcm'],rtol=0,atol=1e-5): raise ValueError('GLCM baseline mismatch')
        self.sd,self.sc=calibration(self.base); self.gcal={k:calibration({'glcm':x}) for k,x in self.vec.items()}
    def image(self,iid):
        with zipfile.ZipFile(self.archive) as z: return decode(z.read(self.members[iid]))
    def query(self,iid=None,path=None,threshold=245,grid='3x2',mode='combined'):
        t=time.perf_counter()
        if grid not in GRIDS: raise ValueError('Invalid grid')
        if iid is not None:
            iid=str(iid).strip().zfill(4)
            if iid not in self.idx: raise ValueError('ID must be 0000–0999')
            j=self.idx[iid]; rgb=self.image(iid); prep=preprocess(rgb); q={f:X[j] for f,X in self.base.items()}; g={k:X[j] for k,X in self.vec.items()}; excluded={iid}; label='gallery:'+iid
        else:
            raw=Path(path).read_bytes(); rgb=resize_rgb(decode(raw)); prep=preprocess(rgb,whiteness_threshold=int(threshold)); q=extract(prep,FeatureParameters()); g,_=spatial_vectors(prep); excluded=self.sha_ids.get(hashlib.sha256(raw).hexdigest(),set()); label='external:'+Path(path).name
        other={f:distances(q[f],X,f,self.sd[f])/self.sc[f] for f,X in self.base.items() if f!='glcm'}
        result={}
        for k in dict.fromkeys(('global',grid)):
            sd,sc=self.gcal[k]; gl=distances(g[k],self.vec[k],'glcm',sd['glcm'])/sc['glcm']; parts={**other,'glcm':gl}
            contributions={group:sum(parts[f] for f in fs)/8 for group,fs in GROUPS.items()}
            total=gl.copy() if mode=='glcm' else sum(contributions.values())
            for i in excluded: total[self.idx[i]]=np.inf
            rank=np.argsort(total,kind='stable')[:5]
            result[k]=[dict(grid=k,rank=r,image_id=self.ids[j],distance_total=float(total[j]),color=float(contributions['color'][j]) if mode=='combined' else '',shape=float(contributions['shape'][j]) if mode=='combined' else '',texture=float(contributions['texture'][j]) if mode=='combined' else '',glcm=float(gl[j])) for r,j in enumerate(rank,1)]
        meta={'query':label,'grid':grid,'mode':mode,'threshold':250 if iid is not None else threshold,'mask_ratio':prep.mask_ratio,'mask_status':prep.status,'elapsed_ms':(time.perf_counter()-t)*1000,'excluded':sorted(excluded),'dimensions':{k:40*GRIDS[k][0]*GRIDS[k][1]+(631 if mode=='combined' else 0) for k in result}}
        return rgb,prep.mask,result,meta

def export(search,rgb,mask,result,meta,out=OUT):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    stamp=time.strftime('%Y%m%d_%H%M%S')+'_'+str(time.time_ns()%1000000000)
    prefix=out/stamp
    rows=[r for lst in result.values() for r in lst]
    with prefix.with_suffix('.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    prefix.with_suffix('.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    img=Image.new('RGB',(1200,170+155*len(result)), 'white'); d=ImageDraw.Draw(img)
    def tile(a,x,y): img.paste(Image.fromarray(a).resize((230,115),Image.Resampling.LANCZOS),(x,y))
    tile(rgb,350,0);tile(np.repeat((mask.astype(np.uint8)*255)[...,None],3,axis=2),590,0);d.text((350,120),'QUERY',fill='black');d.text((590,120),'MASK',fill='black')
    for n,(k,rs) in enumerate(result.items()):
        y=155+n*155;d.text((5,y),f"{k} | {meta['dimensions'][k]} dims | {meta['mode']}",fill='black')
        for i,r in enumerate(rs):
            x=i*240+5;tile(search.image(r['image_id']),x,y+17);d.text((x,y+134),f"{r['rank']}. {r['image_id']}   D={r['distance_total']:.4f}",fill='black')
    img.save(prefix.with_suffix('.png'));return prefix

def gui(args):
    import tkinter as tk
    from tkinter import ttk,filedialog,messagebox
    root=tk.Tk();root.title('FishCBIR | Spatial GLCM + mau sac + hinh dang');root.geometry('1150x730');root.minsize(900,660)
    search=Search(args.db,args.zip)
    grid=tk.StringVar(value='3x2');mode=tk.StringVar(value='combined');iid=tk.StringVar(value='0334');threshold=tk.IntVar(value=245);path=tk.StringVar();status=tk.StringVar(value='Sẵn sàng — nhập ID hoặc chọn ảnh ngoài CSDL');images=[]
    bar=ttk.Frame(root,padding=8);bar.pack(fill='x')
    ttk.Label(bar,text='ID').pack(side='left');ttk.Entry(bar,textvariable=iid,width=7).pack(side='left',padx=4)
    def browse():
        v=filedialog.askopenfilename(filetypes=[('Ảnh','*.png *.jpg *.jpeg *.bmp *.webp'),('Tất cả','*.*')]);
        if v:path.set(v)
    ttk.Button(bar,text='Chọn ảnh ngoài',command=browse).pack(side='left',padx=4)
    ttk.Button(bar,text='Dùng ID',command=lambda:path.set('')).pack(side='left');ttk.Label(bar,text='GLCM').pack(side='left',padx=(10,2));ttk.Combobox(bar,textvariable=grid,values=list(GRIDS)[1:],width=6,state='readonly').pack(side='left')
    ttk.Label(bar,text='Ngưỡng nền').pack(side='left',padx=(10,2));ttk.Spinbox(bar,from_=200,to=255,textvariable=threshold,width=5).pack(side='left');ttk.Combobox(bar,textvariable=mode,values=['combined','glcm'],width=10,state='readonly').pack(side='left',padx=5)
    ttk.Label(root,textvariable=path,wraplength=1080).pack(anchor='w',padx=8)
    body=ttk.Frame(root,padding=8);body.pack(fill='both',expand=True)
    ttk.Label(root,textvariable=status,wraplength=1100).pack(fill='x',padx=10,pady=6)
    def picture(parent,arr,size,caption):
        f=ttk.Frame(parent);f.pack(side='left',expand=True,padx=3)
        p=ImageTk.PhotoImage(Image.fromarray(arr).resize(size,Image.Resampling.LANCZOS));images.append(p)
        l=ttk.Label(f,image=p);l.pack();ttk.Label(f,text=caption,justify='center').pack()
        def enlarge(_):
            win=tk.Toplevel(root);im=ImageTk.PhotoImage(Image.fromarray(arr).resize((800,400),Image.Resampling.LANCZOS));lab=ttk.Label(win,image=im);lab.image=im;lab.pack()
        l.bind('<Button-1>',enlarge)
    def run():
        try:
            status.set('Đang tìm kiếm...');root.update_idletasks(); th=int(threshold.get());
            if not 1<=th<=255:raise ValueError('Ngưỡng phải từ 1 đến 255')
            rgb,mask,results,meta=search.query(None if path.get() else iid.get(),path.get() or None,th,grid.get(),mode.get())
            for child in body.winfo_children():child.destroy()
            images.clear(); qf=ttk.LabelFrame(body,text='Ảnh truy vấn và mask (bấm ảnh để phóng to)');qf.pack(fill='x',pady=3)
            picture(qf,rgb,(230,115),'Query');picture(qf,np.repeat((mask.astype(np.uint8)*255)[...,None],3,axis=2),(230,115),f"Mask: {meta['mask_ratio']:.1%} | {meta['mask_status']}")
            for k,rs in results.items():
                f=ttk.LabelFrame(body,text=f"{k} — {meta['dimensions'][k]} chiều | {meta['mode']}");f.pack(fill='x',pady=4)
                for r in rs:picture(f,search.image(r['image_id']),(170,85),f"#{r['rank']} {r['image_id']}\nD={r['distance_total']:.4f}")
            prefix=export(search,rgb,mask,results,meta);status.set(f"Tìm kiếm: {meta['elapsed_ms']:.1f} ms | Đã lưu CSV, PNG, JSON: {prefix.name} | D chỉ so trong cùng cấu hình")
        except Exception as e:status.set(str(e));messagebox.showerror('Lỗi',str(e))
    ttk.Button(bar,text='TÌM TOP 5',command=run).pack(side='left',padx=5)
    root.mainloop()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--db',type=Path,default=ROOT/'data/fish.db');p.add_argument('--zip',type=Path,default=default_zip());p.add_argument('--check',action='store_true');q=p.add_mutually_exclusive_group();q.add_argument('--query-id');q.add_argument('--query-image',type=Path);p.add_argument('--threshold',type=int,default=245);p.add_argument('--grid',choices=list(GRIDS),default='3x2');p.add_argument('--mode',choices=['combined','glcm'],default='combined');p.add_argument('--out',type=Path,default=OUT);a=p.parse_args()
    if a.check or a.query_id is not None or a.query_image is not None:
        s=Search(a.db,a.zip);print('OK:',len(s.ids),'images; spatial GLCM cache validated.')
        if a.query_id is not None or a.query_image is not None:
            if not 1<=a.threshold<=255:p.error('threshold must be 1..255')
            rgb,mask,r,meta=s.query(a.query_id,a.query_image,a.threshold,a.grid,a.mode);print(json.dumps(meta,ensure_ascii=False,indent=2));
            for k,rows in r.items():print(k,[(x['image_id'],round(x['distance_total'],5)) for x in rows])
            print('Saved',export(s,rgb,mask,r,meta,a.out))
    else:gui(a)
if __name__=='__main__':main()
