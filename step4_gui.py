"""FishCBIR desktop search GUI (Tkinter, no Pillow dependency).

Run from fish_step3 or by double-clicking RUN_FISHCBIR_GUI.bat.
Uses the existing, audited step4_search_profiles.py as a subprocess rather
than reimplementing retrieval math. Does not modify the feature databases.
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

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs' / 'step4_gui'
MODE_INFO = {
    'visual_587': ('THỊ GIÁC NGƯỜI', '587 chiều  •  5 nhóm', '#0f766e'),
    'indices_671': ('CHỈ SỐ ẢNH', '671 chiều  •  8 nhóm', '#1d4ed8'),
    'robust_259': ('ĐỘ BỀN', '259 chiều  •  3 nhóm', '#a16207'),
}
SUPPORTED_IMAGES = {'.png', '.jpg', '.jpeg', '.bmp', '.webp', '.tif', '.tiff'}


def locate_archive(root: Path = ROOT) -> Path | None:
    for p in (root.parent / 'images.zip', root / 'images.zip'):
        if p.is_file():
            return p
    return None


def preflight(root: Path = ROOT) -> tuple[Path, list[str]]:
    need = ('step4_search_profiles.py', 'step4_baseline.py', 'profiles_step4.json',
            'fishcbir/features.py', 'data/fish.db')
    missing = [str(root / name) for name in need if not (root / name).is_file()]
    archive = locate_archive(root)
    if archive is None:
        missing.append(str(root.parent / 'images.zip') + ' hoặc ' + str(root / 'images.zip'))
    return archive, missing


def query_suffix(query_kind: str, query_value: str) -> str:
    if query_kind == 'id':
        if not re.fullmatch(r'\d{4}', query_value):
            raise ValueError('Mã ảnh phải gồm đúng 4 chữ số, ví dụ 0334.')
        return query_value
    return re.sub(r'[^a-zA-Z0-9_-]+', '_', Path(query_value).stem)[:60] or 'external'


def load_result_rows(out: Path, suffix: str, mode_names: list[str]) -> dict[str, list[dict]]:
    result = {}
    for mode in mode_names:
        path = out / f'{suffix}_{mode}_top5.csv'
        if not path.is_file():
            raise FileNotFoundError(f'Chưa tạo file kết quả: {path}')
        with path.open('r', encoding='utf-8-sig', newline='') as fh:
            rows = list(csv.DictReader(fh))
        if len(rows) != 5 or any(row.get('profile') != mode for row in rows):
            raise ValueError(f'File kết quả không hợp lệ: {path}')
        result[mode] = rows
    return result


def read_gallery_members(db_path: Path) -> dict[str, str]:
    with sqlite3.connect(str(db_path)) as con:
        return dict(con.execute('SELECT image_id,zip_member FROM images'))


def encode_thumbnail(image_bytes: bytes, width: int = 218, height: int = 116) -> str:
    import cv2
    import numpy as np
    bgr = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError('Không giải mã được ảnh để hiển thị.')
    h, w = bgr.shape[:2]
    ratio = min(width / w, height / h)
    new_w, new_h = max(1, round(w * ratio)), max(1, round(h * ratio))
    interp = cv2.INTER_AREA if ratio < 1 else cv2.INTER_LINEAR
    scaled = cv2.resize(bgr, (new_w, new_h), interpolation=interp)
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    x0, y0 = (width-new_w)//2, (height-new_h)//2
    canvas[y0:y0+new_h, x0:x0+new_w] = scaled
    ok, encoded = cv2.imencode('.png', canvas)
    if not ok:
        raise RuntimeError('Lỗi mã hóa ảnh hiển thị.')
    return base64.b64encode(encoded).decode('ascii')


class FishCBIRApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title('FishCBIR — Tìm kiếm ảnh cá theo đặc trưng')
        self.root.geometry('1270x820')
        self.root.minsize(980, 630)
        self.root.configure(bg='#f3f6fa')
        self.events: queue.Queue = queue.Queue()
        self.proc: subprocess.Popen | None = None
        self.working = False
        self.photos: list[tk.PhotoImage] = []
        self.query_kind = tk.StringVar(value='id')
        self.query_id = tk.StringVar(value='0334')
        self.query_file = tk.StringVar(value='')
        self.mode_choice = tk.StringVar(value='So sánh 587 & 671')
        self.status = tk.StringVar(value='Sẵn sàng. Nhập mã ảnh hoặc chọn ảnh từ máy.')
        self._build()
        self.root.after(100, self._drain_events)
        self.root.protocol('WM_DELETE_WINDOW', self._on_close)

    def _build(self):
        style = ttk.Style()
        if 'clam' in style.theme_names():
            style.theme_use('clam')
        style.configure('TButton', padding=(10, 8), font=('Segoe UI', 10))
        style.configure('Run.TButton', padding=(16, 9), font=('Segoe UI', 10, 'bold'))
        style.configure('TCombobox', padding=5)
        top = tk.Frame(self.root, bg='#10233f', padx=20, pady=17)
        top.pack(fill='x')
        tk.Label(top, text='FishCBIR', font=('Segoe UI', 23, 'bold'), fg='white', bg='#10233f').pack(anchor='w')
        tk.Label(top, text='Tìm kiếm Top 5 • Đối chiếu chế độ thị giác 587 chiều và chỉ số ảnh 671 chiều',
                 font=('Segoe UI', 10), fg='#c8d7ee', bg='#10233f').pack(anchor='w')

        controls = tk.Frame(self.root, bg='#ffffff', padx=17, pady=12, bd=1, relief='solid')
        controls.pack(fill='x', padx=13, pady=(12, 8))
        line1 = tk.Frame(controls, bg='white')
        line1.pack(fill='x')
        ttk.Radiobutton(line1, text='Ảnh đã lưu (ID)', variable=self.query_kind, value='id').pack(side='left')
        self.id_field = ttk.Entry(line1, textvariable=self.query_id, width=9, font=('Consolas', 12))
        self.id_field.pack(side='left', padx=(8, 8))
        ttk.Button(line1, text='Ngẫu nhiên', command=self._random_id).pack(side='left', padx=(0, 24))
        ttk.Radiobutton(line1, text='Ảnh từ máy', variable=self.query_kind, value='file').pack(side='left')
        ttk.Button(line1, text='Chọn ảnh…', command=self._choose_file).pack(side='left', padx=(8, 8))
        tk.Label(line1, textvariable=self.query_file, bg='white', fg='#475569',
                 font=('Segoe UI', 9), anchor='w').pack(side='left', fill='x', expand=True)

        line2 = tk.Frame(controls, bg='white')
        line2.pack(fill='x', pady=(11, 0))
        tk.Label(line2, text='Chế độ:', bg='white', font=('Segoe UI', 10)).pack(side='left')
        choice = ttk.Combobox(line2, textvariable=self.mode_choice, width=35, state='readonly',
                              values=('So sánh 587 & 671', 'Cả 3 chế độ (thêm 259)'))
        # Keep user-friendly text in the combobox; convert to 'both' or 'all' on run.
        self.mode_combo = choice
        choice.pack(side='left', padx=(8, 12))
        self.run_btn = ttk.Button(line2, text='TÌM KIẾM TOP 5', style='Run.TButton', command=self._start)
        self.run_btn.pack(side='left')
        ttk.Button(line2, text='Mở thư mục kết quả', command=self._open_folder).pack(side='left', padx=(10, 0))
        self.progress = ttk.Progressbar(line2, mode='indeterminate', length=115)
        self.progress.pack(side='right', padx=(5, 4))

        info = tk.Frame(self.root, bg='#f3f6fa', padx=15)
        info.pack(fill='x', pady=(0, 3))
        tk.Label(info, textvariable=self.status, bg='#f3f6fa', fg='#334155',
                 font=('Segoe UI', 10), anchor='w').pack(fill='x')
        tk.Label(info, text='Lưu ý: D thấp hơn nghĩa là gần hơn trong CÙNG chế độ. Không so D giữa 587 và 671.',
                 bg='#f3f6fa', fg='#64748b', font=('Segoe UI', 9)).pack(anchor='w', pady=(3, 1))

        pane = tk.Frame(self.root, bg='#f3f6fa')
        pane.pack(fill='both', expand=True, padx=12, pady=(4, 3))
        self.canvas = tk.Canvas(pane, bg='#f3f6fa', highlightthickness=0)
        ybar = ttk.Scrollbar(pane, orient='vertical', command=self.canvas.yview)
        xbar = ttk.Scrollbar(pane, orient='horizontal', command=self.canvas.xview)
        self.canvas.configure(yscrollcommand=ybar.set, xscrollcommand=xbar.set)
        self.canvas.grid(row=0, column=0, sticky='nsew')
        ybar.grid(row=0, column=1, sticky='ns')
        xbar.grid(row=1, column=0, sticky='ew')
        pane.grid_columnconfigure(0, weight=1)
        pane.grid_rowconfigure(0, weight=1)
        self.content = tk.Frame(self.canvas, bg='#f3f6fa')
        self.content_id = self.canvas.create_window((0, 0), window=self.content, anchor='nw')
        self.content.bind('<Configure>', lambda _: self.canvas.configure(scrollregion=self.canvas.bbox('all')))
        self.canvas.bind('<Configure>', self._adjust_width)
        self.canvas.bind('<Enter>', lambda _: self.canvas.bind_all('<MouseWheel>', self._mouse_wheel))
        self.canvas.bind('<Leave>', lambda _: self.canvas.unbind_all('<MouseWheel>'))
        self._empty_message()

        bottom = tk.Frame(self.root, bg='#e2e8f0', padx=14, pady=6)
        bottom.pack(fill='x')
        self.log = tk.Text(bottom, height=3, font=('Consolas', 9), bg='#eff4fa',
                           fg='#334155', wrap='word', relief='flat', state='disabled')
        self.log.pack(fill='x')
        self._log('Giao diện dùng lại step4_search_profiles.py; không ghi đè CSDL.')

    def _adjust_width(self, _event=None):
        # Two modes fit the window; three remain horizontally scrollable on smaller monitors.
        n = 3 if self.mode_combo.get().startswith('Cả 3') else 2
        desired = n * 385 + 12
        self.canvas.itemconfigure(self.content_id, width=max(self.canvas.winfo_width(), desired))

    def _mouse_wheel(self, event):
        if event.delta:
            self.canvas.yview_scroll(-int(event.delta / 120) or (-1 if event.delta > 0 else 1), 'units')

    def _empty_message(self):
        tk.Label(self.content, text='Nhập mã ảnh (ví dụ 0334) rồi nhấn TÌM KIẾM TOP 5',
                 bg='#f3f6fa', fg='#64748b', font=('Segoe UI', 13), pady=45).pack()

    def _log(self, message: str):
        self.log.configure(state='normal')
        self.log.insert('end', message.strip() + '\n')
        self.log.see('end')
        lines = int(self.log.index('end-1c').split('.')[0])
        if lines > 85:
            self.log.delete('1.0', f'{lines-70}.0')
        self.log.configure(state='disabled')

    def _random_id(self):
        self.query_kind.set('id')
        self.query_id.set(f'{random.randrange(1000):04d}')

    def _choose_file(self):
        path = filedialog.askopenfilename(
            title='Chọn ảnh cá',
            filetypes=[('Ảnh cá', '*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff'), ('Tất cả', '*.*')])
        if path:
            self.query_file.set(path)
            self.query_kind.set('file')

    def _start(self):
        if self.working:
            return
        archive, missing = preflight()
        if missing:
            messagebox.showerror('Thiếu file của dự án', 'Kiểm tra các đường dẫn:\n\n' + '\n'.join(missing))
            return
        kind = self.query_kind.get()
        value = self.query_id.get().strip() if kind == 'id' else self.query_file.get().strip()
        try:
            suffix = query_suffix(kind, value)
            if kind == 'file':
                image = Path(value)
                if not image.is_file() or image.suffix.lower() not in SUPPORTED_IMAGES:
                    raise ValueError('Hãy chọn một file ảnh hợp lệ (PNG, JPG, BMP, WEBP hoặc TIFF).')
        except ValueError as err:
            messagebox.showwarning('Truy vấn chưa hợp lệ', str(err))
            return
        modes = 'all' if self.mode_combo.get().startswith('Cả 3') else 'both'
        mode_names = ['visual_587', 'indices_671'] + (['robust_259'] if modes == 'all' else [])
        cmd = [sys.executable, '-u', str(ROOT / 'step4_search_profiles.py'),
               '--zip', str(archive), '--db', str(ROOT / 'data/fish.db'),
               '--profiles', str(ROOT / 'profiles_step4.json'),
               '--out', str(OUT), '--modes', modes, '--top', '5']
        cmd += ['--query-id', value] if kind == 'id' else ['--query-image', value]
        self.working = True
        self.run_btn.configure(state='disabled')
        self.progress.start(10)
        self.status.set('Đang trích xuất truy vấn và so sánh với 1.000 ảnh…')
        self._log(f'RUN: {kind}={value} | modes={modes}')
        threading.Thread(target=self._worker, args=(cmd, suffix, mode_names, kind, value), daemon=True).start()

    def _worker(self, cmd: list[str], suffix: str, modes: list[str], kind: str, value: str):
        try:
            creationflags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
            self.proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE,
                                         stderr=subprocess.STDOUT, text=True, encoding='utf-8',
                                         errors='replace', bufsize=1, creationflags=creationflags)
            assert self.proc.stdout is not None
            for line in self.proc.stdout:
                if line.strip():
                    self.events.put(('log', line.strip()))
            code = self.proc.wait()
            if code:
                self.events.put(('error', f'Chương trình tìm kiếm kết thúc với mã lỗi {code}. Xem log bên dưới.'))
            else:
                result = load_result_rows(OUT, suffix, modes)
                self.events.put(('done', (result, kind, value)))
        except Exception as exc:
            self.events.put(('error', f'{type(exc).__name__}: {exc}'))
        finally:
            self.proc = None

    def _drain_events(self):
        while True:
            try:
                tag, payload = self.events.get_nowait()
            except queue.Empty:
                break
            if tag == 'log':
                self._log(payload)
                if payload.startswith('Calibrating'):
                    self.status.set('Đang hiệu chuẩn khoảng cách các nhóm đặc trưng…')
            elif tag == 'error':
                self._finish()
                self.status.set('Có lỗi. Xem log để biết nguyên nhân.')
                messagebox.showerror('Không thể tìm kiếm', payload)
            elif tag == 'done':
                self._finish()
                try:
                    rows, kind, value = payload
                    self._render(rows, kind, value)
                    self.status.set('Đã tìm kiếm xong. Top 5 và báo cáo CSV/JSON/PNG đã được lưu.')
                except Exception as exc:
                    self.status.set('Tìm kiếm xong nhưng không thể hiển thị ảnh.')
                    messagebox.showerror('Lỗi hiển thị', str(exc))
        self.root.after(120, self._drain_events)

    def _finish(self):
        self.working = False
        self.run_btn.configure(state='normal')
        self.progress.stop()

    def _render(self, results: dict[str, list[dict]], kind: str, query_value: str):
        for child in self.content.winfo_children():
            child.destroy()
        self.photos.clear()
        for i in range(3):
            self.content.columnconfigure(i, weight=1 if i < len(results) else 0,
                                         minsize=365 if i < len(results) else 0)
        archive = locate_archive()
        members = read_gallery_members(ROOT / 'data/fish.db')
        query_data = None
        with zipfile.ZipFile(archive) as z:
            if kind == 'id':
                query_data = z.read(members[query_value])
            else:
                query_data = Path(query_value).read_bytes()
            header = tk.Frame(self.content, bg='white', padx=12, pady=10, bd=1, relief='solid')
            header.grid(row=0, column=0, columnspan=len(results), sticky='ew', padx=6, pady=(2, 10))
            preview = self._photo(encode_thumbnail(query_data, 285, 142))
            tk.Label(header, image=preview, bg='white').pack(side='left', padx=(0, 16))
            info = tk.Frame(header, bg='white')
            info.pack(side='left', anchor='center')
            tk.Label(info, text='ẢNH TRUY VẤN', font=('Segoe UI', 11, 'bold'),
                     bg='white', fg='#0f172a').pack(anchor='w')
            label = f'Mã ảnh: {query_value}' if kind == 'id' else f'File: {Path(query_value).name}'
            tk.Label(info, text=label, bg='white', fg='#334155',
                     font=('Segoe UI', 10)).pack(anchor='w', pady=(5, 0))
            warning = ('Ảnh thuộc CSDL; chính ảnh truy vấn bị loại khỏi Top 5.' if kind == 'id' else
                       'Ảnh từ máy: cần nền trắng và cá nhìn ngang để phù hợp dữ liệu.')
            tk.Label(info, text=warning, bg='white', fg='#64748b',
                     font=('Segoe UI', 9), wraplength=510, justify='left').pack(anchor='w', pady=(5, 0))

            for col, (mode, items) in enumerate(results.items()):
                title, subtitle, accent = MODE_INFO[mode]
                column = tk.Frame(self.content, bg='white', bd=1, relief='solid', padx=9, pady=9)
                column.grid(row=1, column=col, sticky='nsew', padx=6, pady=(0, 8))
                badge = tk.Frame(column, bg=accent, padx=10, pady=8)
                badge.pack(fill='x', pady=(0, 6))
                tk.Label(badge, text=title, font=('Segoe UI', 11, 'bold'),
                         fg='white', bg=accent).pack(anchor='w')
                tk.Label(badge, text=subtitle, font=('Segoe UI', 9),
                         fg='white', bg=accent).pack(anchor='w')
                for row in items:
                    rank, image_id = row['rank'], row['image_id']
                    card = tk.Frame(column, bg='#f8fafc', bd=1, relief='solid', padx=6, pady=7)
                    card.pack(fill='x', pady=3)
                    data = z.read(members[image_id])
                    thumb = self._photo(encode_thumbnail(data))
                    tk.Label(card, image=thumb, bg='#f8fafc').pack(side='left', padx=(0, 9))
                    meta = tk.Frame(card, bg='#f8fafc')
                    meta.pack(side='left', fill='both', expand=True)
                    tk.Label(meta, text=f'#{rank}  {image_id}', font=('Segoe UI', 12, 'bold'),
                             fg='#0f172a', bg='#f8fafc').pack(anchor='w')
                    tk.Label(meta, text=f'D = {float(row["distance_total"]):.4f}',
                             font=('Consolas', 9), fg='#475569', bg='#f8fafc').pack(anchor='w', pady=(6, 0))
        self._adjust_width()
        self.canvas.yview_moveto(0)
        self.canvas.xview_moveto(0)

    def _photo(self, base64_data: str) -> tk.PhotoImage:
        im = tk.PhotoImage(data=base64_data, format='png')
        self.photos.append(im)
        return im

    def _open_folder(self):
        OUT.mkdir(parents=True, exist_ok=True)
        if os.name == 'nt':
            os.startfile(str(OUT))
        elif sys.platform == 'darwin':
            subprocess.Popen(['open', str(OUT)])
        else:
            subprocess.Popen(['xdg-open', str(OUT)])

    def _on_close(self):
        if self.working:
            if not messagebox.askyesno('Đóng chương trình', 'Đang tìm kiếm. Bạn muốn dừng và đóng?'):
                return
            if self.proc is not None and self.proc.poll() is None:
                self.proc.terminate()
        self.root.destroy()


def main():
    if '--check' in sys.argv:
        archive, missing = preflight()
        print('FishCBIR GUI — kiểm tra file phụ thuộc')
        print('Project:', ROOT)
        print('Ảnh:', archive or 'MISSING')
        if missing:
            for item in missing:
                print('MISSING:', item)
            raise SystemExit(2)
        print('OK: Đầy đủ file; có thể chạy giao diện.')
        return
    root = tk.Tk()
    FishCBIRApp(root)
    root.mainloop()


if __name__ == '__main__':
    main()
