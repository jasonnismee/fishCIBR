"""FishCBIR compact desktop GUI: two Top-5 columns, thumbnails, no scrolling.

Requires original step4_baseline.py, step4_search_profiles.py and profiles_step4.json.
The default comparison is 671 vs auto-learned 671 if weights exist;
otherwise 671 vs 587. Click 'TỰ HỌC TỶ LỆ' to train with human_ratings.csv.
"""
from __future__ import annotations

import base64
import csv
import os
from pathlib import Path
import queue
import random
import re
import sqlite3
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import zipfile

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs'/'step4_compact'
LEARNED=ROOT/'outputs'/'step4_weight_learning'/'group_weights_optimized.json'
INDICES_LEARNED=ROOT/'outputs'/'step4_weight_learning'/'group_weights_indices.json'
MODES={
    'indices': ('671 vs TỰ HỌC CHỈ SỐ','auto_indices_671','TỰ HỌC THEO CHỈ SỐ','Tối ưu 3 loại', '#0f766e'),
    'human': ('671 vs TỰ HỌC NGƯỜI','auto_human_671','TỰ HỌC THEO NGƯỜI','Dùng điểm chấm 0–3', '#0e7490'),
    'visual': ('671 vs THỊ GIÁC 587','visual_587','THỊ GIÁC 587','5 nhóm đặc trưng', '#7c3aed'),
    'robust': ('671 vs ĐỘ BỀN 259','robust_259','ĐỘ BỀN 259','Phục hồi ảnh biến đổi','#b45309'),
}


def archive_path():
    for candidate in (ROOT.parent/'images.zip', ROOT/'images.zip'):
        if candidate.is_file():return candidate
    return None


def preflight():
    files=('step4_baseline.py','step4_search_profiles.py','step4_search_compact.py',
           'step4_learn_group_weights.py','step4_learn_numeric_weights.py','profiles_step4.json','fishcbir/features.py','data/fish.db')
    missing=[str(ROOT/x) for x in files if not (ROOT/x).is_file()]
    if archive_path() is None:missing.append('images.zip tại D:\\FISHCBIR hoặc fish_step3')
    return missing


def png_photo(b:bytes,width:int,height:int):
    import cv2
    import numpy as np
    image=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR)
    if image is None:raise ValueError('Không đọc được ảnh')
    ih,iw=image.shape[:2];scale=min(width/iw,height/ih)
    dst=cv2.resize(image,(max(1,round(iw*scale)),max(1,round(ih*scale))),
                   interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
    canvas=np.full((height,width,3),255,dtype=np.uint8)
    y=(height-dst.shape[0])//2;x=(width-dst.shape[1])//2
    canvas[y:y+dst.shape[0],x:x+dst.shape[1]]=dst
    ok,enc=cv2.imencode('.png',canvas)
    if not ok:raise RuntimeError('Không mã hóa được ảnh xem trước')
    return tk.PhotoImage(data=base64.b64encode(enc.tobytes()),format='png')


def load_gallery_map():
    with sqlite3.connect(str(ROOT/'data/fish.db')) as con:
        return dict(con.execute('SELECT image_id,zip_member FROM images'))


class App:
    def __init__(self,root):
        self.root=root
        root.title('FishCBIR | Tìm cá tương đồng — bản gọn')
        screen_w,screen_h=root.winfo_screenwidth(),root.winfo_screenheight()
        root.geometry(f'{min(1150,screen_w-40)}x{min(690,screen_h-85)}')
        root.minsize(min(875,screen_w-40),min(565,screen_h-85))
        root.configure(bg='#eef2f7')
        self.events=queue.Queue();self.proc=None;self.working=False
        self.members=None;self.gallery_zip=archive_path()
        self.kind=tk.StringVar(value='gallery');self.qid=tk.StringVar(value='0334');self.file=tk.StringVar(value='')
        self.compare=tk.StringVar(value='indices' if INDICES_LEARNED.is_file() else ('human' if LEARNED.is_file() else 'visual'))
        self.status=tk.StringVar(value='Sẵn sàng. Ảnh thu nhỏ giúp xem đủ Top 5 mà không cuộn.')
        self.images={};self.query_bytes=None;self.widgets=[];self.thumbnails=[]
        self.thumb_size=(160,70);self.pending_resize=None
        self._build()
        root.after(100,self._poll)
        root.protocol('WM_DELETE_WINDOW',self._close)
        root.bind('<Return>',lambda _:self._start())
        root.bind('<Configure>',self._on_resize)

    def _build(self):
        style=ttk.Style()
        if 'clam' in style.theme_names():style.theme_use('clam')
        style.configure('TButton',padding=(7,5),font=('Segoe UI',9))
        style.configure('Accent.TButton',padding=(10,6),font=('Segoe UI',9,'bold'))
        self.root.grid_columnconfigure(0,weight=1)
        self.root.grid_rowconfigure(3,weight=1)

        banner=tk.Frame(self.root,bg='#10243d',height=43)
        banner.grid(row=0,column=0,sticky='ew');banner.grid_propagate(False)
        tk.Label(banner,text='  FishCBIR',fg='white',bg='#10243d',font=('Segoe UI',17,'bold')).pack(side='left',pady=6)
        tk.Label(banner,text='Tìm kiếm Top 5  |  Bảng đối chiếu hai chế độ',fg='#c7d9f1',bg='#10243d',font=('Segoe UI',9)).pack(side='left',padx=14)

        control=tk.Frame(self.root,bg='white',height=113,highlightbackground='#dbe4ef',highlightthickness=1)
        control.grid(row=1,column=0,sticky='ew',padx=9,pady=(7,4));control.grid_propagate(False)
        ctl=tk.Frame(control,bg='white');ctl.pack(side='left',fill='both',expand=True,padx=12,pady=7)
        row1=tk.Frame(ctl,bg='white');row1.pack(fill='x')
        ttk.Radiobutton(row1,text='Mã trong CSDL',variable=self.kind,value='gallery').pack(side='left')
        ttk.Entry(row1,textvariable=self.qid,width=7,font=('Consolas',11)).pack(side='left',padx=(5,8))
        ttk.Button(row1,text='Ngẫu nhiên',command=self._random).pack(side='left',padx=(0,15))
        ttk.Radiobutton(row1,text='Ảnh từ máy',variable=self.kind,value='file').pack(side='left')
        ttk.Button(row1,text='Chọn ảnh',command=self._choose).pack(side='left',padx=(6,6))
        tk.Label(row1,textvariable=self.file,bg='white',fg='#64748b',anchor='w',font=('Segoe UI',8),width=24).pack(side='left',fill='x',expand=True)
        row2=tk.Frame(ctl,bg='white');row2.pack(fill='x',pady=(10,0))
        tk.Label(row2,text='So sánh:',bg='white',font=('Segoe UI',9,'bold')).pack(side='left')
        self.mode_box=ttk.Combobox(row2,state='readonly',width=25,values=[x[0] for x in MODES.values()],font=('Segoe UI',9))
        self.mode_box.set(MODES[self.compare.get()][0]);self.mode_box.pack(side='left',padx=(6,6))
        self.mode_box.bind('<<ComboboxSelected>>',self._mode_change)
        self.search=ttk.Button(row2,text='TÌM TOP 5',style='Accent.TButton',command=self._start)
        self.search.pack(side='left',padx=(0,5))
        self.learn=ttk.Button(row2,text='TỰ HỌC TỶ LỆ',command=self._train)
        self.learn.pack(side='left',padx=(0,5))
        self.train_kind=ttk.Combobox(row2,state='readonly',width=12,values=['Theo chỉ số','Theo người'],font=('Segoe UI',9))
        self.train_kind.set('Theo chỉ số');self.train_kind.pack(side='left',padx=(0,5))
        ttk.Button(row2,text='Mở kết quả',command=self._open_results).pack(side='left')
        self.busy=ttk.Progressbar(row2,mode='indeterminate',length=70)
        self.busy.pack(side='right')

        preview=tk.Frame(control,bg='#f1f5f9',width=180,height=94)
        preview.pack(side='right',padx=(2,11),pady=6);preview.pack_propagate(False)
        self.query_widget=tk.Label(preview,bg='white',text='Ảnh truy vấn\n0334',font=('Segoe UI',10))
        self.query_widget.pack(fill='both',expand=True)
        self.query_img=None

        statusbar=tk.Frame(self.root,bg='#eef2f7')
        statusbar.grid(row=2,column=0,sticky='ew',padx=12,pady=(0,3))
        tk.Label(statusbar,textvariable=self.status,bg='#eef2f7',fg='#334155',anchor='w',font=('Segoe UI',9)).pack(side='left',fill='x',expand=True)
        tk.Label(statusbar,text='D càng thấp càng gần • không so D giữa hai chế độ',bg='#eef2f7',fg='#64748b',font=('Segoe UI',8)).pack(side='right')

        self.results=tk.Frame(self.root,bg='#eef2f7')
        self.results.grid(row=3,column=0,sticky='nsew',padx=9,pady=(0,6))
        self.results.grid_columnconfigure(0,weight=1,uniform='columns')
        self.results.grid_columnconfigure(1,weight=1,uniform='columns')
        self.results.grid_rowconfigure(0,weight=1)
        self.cols=[]
        for col in range(2):
            column=tk.Frame(self.results,bg='white',bd=1,relief='solid')
            column.grid(row=0,column=col,sticky='nsew',padx=(0 if col==0 else 4,4 if col==0 else 0))
            column.grid_columnconfigure(0,weight=1)
            column.grid_rowconfigure(0,weight=0)
            for k in range(1,6):column.grid_rowconfigure(k,weight=1,uniform='results')
            hdr=tk.Label(column,text='TÌM KIẾM',font=('Segoe UI',10,'bold'),fg='white',bg='#2563eb',height=2,anchor='w',padx=12)
            hdr.grid(row=0,column=0,sticky='ew')
            cards=[]
            for rank in range(5):
                card=tk.Frame(column,bg='white',highlightthickness=1,highlightbackground='#eef2f7')
                card.grid(row=rank+1,column=0,sticky='nsew',padx=5,pady=1)
                thumb=tk.Label(card,bg='#f8fafc',fg='#94a3b8',text='Ảnh #'+str(rank+1),width=18,cursor='hand2')
                thumb.pack(side='left',padx=(5,9),pady=3)
                meta=tk.Frame(card,bg='white');meta.pack(side='left',fill='both',expand=True,pady=4)
                name=tk.Label(meta,text=f'#{rank+1} —',font=('Segoe UI',11,'bold'),fg='#1e293b',bg='white',anchor='w')
                name.pack(fill='x')
                d=tk.Label(meta,text='D = —',font=('Consolas',9),fg='#64748b',bg='white',anchor='w')
                d.pack(fill='x',pady=(5,0))
                cards.append((thumb,name,d))
            self.cols.append((hdr,cards))
        self._set_titles('visual')

        foot=tk.Frame(self.root,bg='#e0e7ef',height=22)
        foot.grid(row=4,column=0,sticky='ew');foot.grid_propagate(False)
        tk.Label(foot,text='Bấm vào ảnh nhỏ để xem lớn  •  Không thay đổi fish.db  •  Ảnh nằm trong gallery tự loại chính nó',bg='#e0e7ef',fg='#475569',font=('Segoe UI',8)).pack(anchor='w',padx=10,pady=3)

    def _random(self):
        self.kind.set('gallery');self.qid.set(f'{random.randrange(1000):04d}')
        self._preview_query()

    def _choose(self):
        path=filedialog.askopenfilename(title='Chọn ảnh cá',filetypes=[('Ảnh', '*.jpg *.jpeg *.png *.webp *.bmp *.tif *.tiff'),('All files','*.*')])
        if path:self.file.set(path);self.kind.set('file');self._preview_query()

    def _mode_change(self,_=None):
        display=self.mode_box.get()
        mode=next((k for k,v in MODES.items() if v[0]==display),'visual')
        self.compare.set(mode);self._set_titles(mode)

    def _set_titles(self,mode):
        hdr=self.cols[0][0];hdr.configure(text='CHỈ SỐ ẢNH / BASELINE 671',bg='#1d4ed8')
        _,_,label,description,color=MODES[mode]
        self.cols[1][0].configure(text=f'{label}  •  {description}',bg=color)

    def _query(self):
        kind=self.kind.get()
        val=self.qid.get().strip() if kind=='gallery' else self.file.get().strip()
        if kind=='gallery':
            if not re.fullmatch(r'\d{4}',val):raise ValueError('Nhập đúng mã ảnh 4 chữ số (ví dụ 0334).')
            if self.members is None:self.members=load_gallery_map()
            if val not in self.members:raise ValueError('Mã ảnh không tồn tại trong CSDL: '+val)
        else:
            path=Path(val)
            if not path.is_file() or path.suffix.lower() not in ('.png','.jpg','.jpeg','.webp','.bmp','.tif','.tiff'):
                raise ValueError('Hãy chọn file ảnh hợp lệ trên máy.')
        return kind,val

    def _get_query_bytes(self,kind,value):
        if kind=='gallery':
            if self.members is None:self.members=load_gallery_map()
            with zipfile.ZipFile(self.gallery_zip) as z:return z.read(self.members[value])
        return Path(value).read_bytes()

    def _preview_query(self,kind=None,value=None):
        try:
            if kind is None:kind,value=self._query()
            b=self._get_query_bytes(kind,value)
            self.query_bytes=b
            self.query_img=png_photo(b,178,92)
            self.query_widget.configure(image=self.query_img,text='')
        except Exception:
            pass

    def _start(self):
        if self.working:return
        missing=preflight()
        if missing:
            messagebox.showerror('Thiếu file', 'Các file đang thiếu:\n'+'\n'.join(missing));return
        self.gallery_zip=archive_path()
        try:kind,value=self._query()
        except ValueError as exc:messagebox.showwarning('Ảnh truy vấn',str(exc));return
        mode=self.compare.get()
        if (mode=='human' and not LEARNED.is_file()) or (mode=='indices' and not INDICES_LEARNED.is_file()):
            messagebox.showinfo('Chưa có tỷ lệ tự học','Hãy bấm TỰ HỌC TỶ LỆ trước, hoặc chọn so sánh 671 và 587.');return
        self._preview_query(kind,value)
        cmd=[sys.executable,'-u',str(ROOT/'step4_search_compact.py'),
             '--zip',str(self.gallery_zip),'--db',str(ROOT/'data/fish.db'),
             '--out',str(OUT),'--compare',mode,'--no-png']
        cmd += ['--query-id',value] if kind=='gallery' else ['--query-image',value]
        suffix=value if kind=='gallery' else re.sub(r'[^a-zA-Z0-9_-]+','_',Path(value).stem)[:60] or 'external'
        self._launch(cmd,'search',(suffix,mode,kind,value))

    def _train(self):
        if self.working:return
        missing=preflight()
        if missing:
            messagebox.showerror('Thiếu file', 'Các file đang thiếu:\n'+'\n'.join(missing));return
        human=self.train_kind.get()=='Theo người'
        script='step4_learn_group_weights.py' if human else 'step4_learn_numeric_weights.py'
        if human and not (ROOT/'outputs'/'human_ratings.csv').is_file():
            messagebox.showwarning('Thiếu điểm đánh giá','Không thấy outputs\\human_ratings.csv. Chọn Theo chỉ số để tự học không cần điểm chấm.');return
        if not (ROOT/script).is_file():
            messagebox.showerror('Thiếu chương trình','Không thấy '+script);return
        cmd=[sys.executable,'-u',str(ROOT/script),'--db',str(ROOT/'data/fish.db'),'--trials','60']
        if human:cmd += ['--ratings',str(ROOT/'outputs'/'human_ratings.csv')]
        else:cmd += ['--zip',str(self.gallery_zip or archive_path())]
        self._launch(cmd,'train','human' if human else 'indices')

    def _launch(self,cmd,task,metadata):
        self.working=True;self.search.configure(state='disabled');self.learn.configure(state='disabled')
        self.busy.start(12)
        self.status.set(('Đang tối ưu tỷ lệ theo '+('điểm người chấm...' if metadata=='human' else 'chỉ số RGB/mask/cạnh...')) if task=='train' else 'Đang tìm Top 5 trên 1.000 ảnh...')
        threading.Thread(target=self._worker,args=(cmd,task,metadata),daemon=True).start()

    def _worker(self,cmd,task,metadata):
        last=[]
        try:
            flags=getattr(subprocess,'CREATE_NO_WINDOW',0)
            self.proc=subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                        text=True,encoding='utf-8',errors='replace',creationflags=flags)
            for line in self.proc.stdout:
                if line.strip():
                    last.append(line.strip());last=last[-18:]
            code=self.proc.wait()
            if code:
                self.events.put(('error','\n'.join(last[-12:]) or f'Chương trình lỗi {code}'))
            elif task=='train':self.events.put(('trained',(metadata,'\n'.join(last[-9:]))))
            else:self.events.put(('searched',metadata))
        except Exception as exc:self.events.put(('error',f'{type(exc).__name__}: {exc}'))
        finally:self.proc=None

    def _poll(self):
        try:
            while True:
                name,payload=self.events.get_nowait()
                self.working=False;self.busy.stop()
                self.search.configure(state='normal');self.learn.configure(state='normal')
                if name=='error':
                    self.status.set('Có lỗi; xem thông báo.');messagebox.showerror('FishCBIR',payload)
                elif name=='trained':
                    kind,msg=payload
                    self.compare.set(kind);self.mode_box.set(MODES[kind][0]);self._set_titles(kind)
                    self.status.set('Đã tự học và lưu tỷ lệ; bấm TÌM TOP 5 để so sánh với 671 gốc.')
                    messagebox.showinfo('Hoàn thành tự học',msg[-1400:])
                elif name=='searched':
                    try:
                        self._display(*payload)
                        self.status.set('Đã xếp hạng 2 chế độ; bấm vào ảnh để phóng to. CSV + JSON đã lưu.')
                    except Exception as exc:
                        self.status.set('Kết quả có nhưng không hiển thị được ảnh.')
                        messagebox.showerror('Lỗi hiển thị',f'{type(exc).__name__}: {exc}')
        except queue.Empty:pass
        self.root.after(100,self._poll)

    def _display(self,suffix,compare,kind,value):
        mode_right=MODES[compare][1]
        names=['indices_671',mode_right]
        result={}
        for name in names:
            path=OUT/f'{suffix}_{name}_top5.csv'
            with path.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
            if len(rows)!=5:raise ValueError('Sai số kết quả của '+str(path))
            result[name]=rows
        if self.members is None:self.members=load_gallery_map()
        self.images={}
        with zipfile.ZipFile(self.gallery_zip) as z:
            for rows in result.values():
                for row in rows:
                    iid=row['image_id']
                    if iid not in self.images:self.images[iid]=z.read(self.members[iid])
        self.widgets=[]
        for column,mode in enumerate(names):
            for ix,row in enumerate(result[mode]):
                thumb,label,d=self.cols[column][1][ix]
                iid=row['image_id']
                label.configure(text=f'#{ix+1}   Ảnh {iid}')
                d.configure(text=f'D = {float(row["distance_total"]):.4f}')
                thumb.bind('<Button-1>',lambda _,im=iid:self._zoom(im))
                self.widgets.append((thumb,iid))
        self._update_thumbnails(force=True)

    def _update_thumbnails(self,force=False):
        height=self.results.winfo_height()
        # Scale down when height becomes cramped. Never create a scrollbar.
        h=max(39,min(70,int((height-48)/5)-10))
        w=int(2.15*h)
        if not force and (w,h)==self.thumb_size:return
        self.thumb_size=(w,h)
        self.thumbnails=[]
        for thumb,iid in self.widgets:
            p=png_photo(self.images[iid],w,h)
            thumb.configure(image=p,text='',width=w,height=h)
            self.thumbnails.append(p)

    def _on_resize(self,event):
        if event.widget is not self.root:return
        if self.pending_resize is not None:self.root.after_cancel(self.pending_resize)
        self.pending_resize=self.root.after(200,self._deferred_resize)

    def _deferred_resize(self):
        self.pending_resize=None
        if self.widgets:self._update_thumbnails()

    def _zoom(self,iid):
        b=self.images.get(iid)
        if not b:return
        wnd=tk.Toplevel(self.root);wnd.title(f'Ảnh {iid} • Xem lớn');wnd.configure(bg='white')
        p=png_photo(b,800,400)
        lbl=tk.Label(wnd,image=p,bg='white');lbl.image=p;lbl.pack(padx=12,pady=12)
        ttk.Button(wnd,text='Đóng',command=wnd.destroy).pack(pady=(0,8))
        wnd.resizable(False,False)

    def _open_results(self):
        OUT.mkdir(parents=True,exist_ok=True)
        if os.name=='nt':os.startfile(str(OUT))
        elif sys.platform=='darwin':subprocess.Popen(['open',str(OUT)])
        else:subprocess.Popen(['xdg-open',str(OUT)])

    def _close(self):
        if self.working:
            if not messagebox.askyesno('Đóng','Đang chạy. Bạn có muốn dừng?'):return
            if self.proc and self.proc.poll() is None:self.proc.terminate()
        self.root.destroy()


def main():
    if '--check' in sys.argv:
        missing=preflight()
        print('FishCBIR compact GUI:',ROOT)
        print('Archive:',archive_path())
        print('Human learned profile:',LEARNED if LEARNED.is_file() else 'Not trained yet')
        print('Numeric learned profile:',INDICES_LEARNED if INDICES_LEARNED.is_file() else 'Not trained yet')
        if missing:
            for x in missing:print('MISSING:',x)
            raise SystemExit(2)
        print('READY: required files found')
        return
    root=tk.Tk();app=App(root)
    if '--smoke-ui' in sys.argv:
        def stop():
            root.update_idletasks()
            print('GUI SIZE:',root.winfo_width(),root.winfo_height())
            print('RESULT AREA:',app.results.winfo_width(),app.results.winfo_height())
            for i,(hdr,cards) in enumerate(app.cols):
                print('COLUMN',i,'card heights',[t[0].master.winfo_height() for t in cards])
            root.destroy()
        root.after(850,stop)
    root.mainloop()

if __name__=='__main__':main()
