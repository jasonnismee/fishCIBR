"""Make separate, side-by-side reports; never equate human, image-index and identity metrics."""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
from step4_dual_common import dump_csv

HEADERS={'baseline_671':'Baseline 671','candidate_883':'Candidate 883',
         'exhaustive_255':'Exhaustive 255','optuna_tpe':'Optuna TPE'}
SECTIONS=[
 ('HUMAN 0–3 + A/B','human','ndcg_at_5_pool','NDCG@5 trên ứng viên đã chấm',
  'Nhãn cảm nhận của người, không phải đánh giá trên toàn bộ 1.000 ảnh'),
 ('HUMAN 0–3 + A/B','human','precision_at_5_pool','Precision@5 (điểm >=2)',
  'Dựa trên người chấm, phụ thuộc độ khó tập ảnh'),
 ('HUMAN 0–3 + A/B','human','pairwise_accuracy','Pairwise accuracy',
  'Chỉ từ các cặp A/B có lựa chọn dứt khoát; có thể chủ yếu từ 0334'),
 ('CHỈ SỐ ẢNH TỰ ĐỘNG','image_indices','index_ndcg_at_5','NDCG@5 theo chỉ số ảnh',
  'Nhãn tự động từ RGB, mask IoU và cạnh, KHÔNG phải ground truth con người'),
 ('CHỈ SỐ ẢNH TỰ ĐỘNG','image_indices','reference_overlap_at_5','Trùng Top5 chỉ số ảnh',
  'Giao Top5 CBIR với Top5 của chỉ số tự động trên 999 ứng viên'),
 ('CHỈ SỐ ẢNH TỰ ĐỘNG','image_indices','mean_index_at_5','Điểm chỉ số ảnh Top5',
  'Điểm RGB/shape/edge trung bình, 0–1, càng cao càng sát tiêu chí tự chọn'),
 ('ĐỘ BỀN KỸ THUẬT','numeric','hit_at_1','Hit@1 tìm lại ảnh gốc',
  'Ảnh truy vấn là ảnh gốc bị biến đổi, ảnh gốc có mặt trong gallery'),
 ('ĐỘ BỀN KỸ THUẬT','numeric','recall_at_5','Recall@5 tìm lại ảnh gốc',
  'Không đánh giá mức giống giữa các con cá khác nhau'),
 ('ĐỘ BỀN KỸ THUẬT','numeric','mrr','MRR tìm lại ảnh gốc',
  'Trung bình nghịch đảo hạng của ảnh gốc'),
]


def read(path):
    if not path.is_file():return None
    with path.open('r',newline='',encoding='utf-8-sig') as f:
        return {r['model']:r for r in csv.DictReader(f) if r['split']=='test'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('outputs/step4_optimization'))
    a=p.parse_args()
    datasets={n:read(a.root/n/'comparison_by_split.csv') for n in ('human','image_indices','numeric')}
    if not any(v is not None for v in datasets.values()):
        raise RuntimeError('No results. Run step4_optimize_human.py or step4_optimize_image_indices.py first.')
    out=[]
    for title,dataset,metric,display,note in SECTIONS:
        row=dict(he_quy_chieu=title,metric=metric,chi_so=display,
                 **{HEADERS[m]: (
                      round(float(datasets[dataset][m][metric]),6)
                      if datasets[dataset] and m in datasets[dataset]
                      and datasets[dataset][m].get(metric) not in ('',None,'None') else '')
                    for m in HEADERS},dien_giai=note)
        out.append(row)
    path=a.root/'SO_SANH_BA_HE_QUY_CHIEU.csv'
    dump_csv(path,out)
    lines=['# FishCBIR — So sánh ba hệ quy chiếu đánh giá','',
        'Báo cáo này tổng hợp **test partition** của các thí nghiệm, không dùng test để chọn mô hình.',
        'Ba hệ điểm **không có cùng ground truth**, vì vậy không tính trung bình hoặc xếp hạng chung giữa chúng.','']
    cols=['Baseline 671','Candidate 883','Exhaustive 255','Optuna TPE']
    for title,dataset in [('1. Theo người chấm (0–3 / A-B)','human'),
                          ('2. Theo chỉ số ảnh kỹ thuật','image_indices'),
                          ('3. Theo độ bền trước biến đổi','numeric')]:
        lines.extend(['## '+title,'',
                      '| Chỉ số | '+' | '.join(cols)+' |',
                      '|---|'+'---:|'*len(cols)])
        for row in out:
            if row['he_quy_chieu'] not in (('HUMAN 0–3 + A/B' if dataset=='human' else
                                         'CHỈ SỐ ẢNH TỰ ĐỘNG' if dataset=='image_indices' else 'ĐỘ BỀN KỸ THUẬT'),):continue
            cells=[f"{row[c]:.4f}" if isinstance(row[c],(float,int)) else '—' for c in cols]
            lines.append('| '+row['chi_so']+' | '+' | '.join(cells)+' |')
        lines.extend(['','**Giới hạn:** '+
            ('Các ứng viên chưa được chấm không được coi là không liên quan.' if dataset=='human' else
             'Các chỉ số RGB, mask IoU, cạnh là thước đo tự chọn, không có chân lý khách quan về thị giác.' if dataset=='image_indices' else
             'Tìm lại đúng ảnh cá sau chỉnh sửa ảnh không bảo đảm tìm đúng cá khác nhưng trông giống.'),''])
    lines.extend(['## Kết luận phương pháp','',
        '- Chỉ chọn cấu hình cho mục tiêu **thị giác con người** dựa trên đánh giá của người ở các truy vấn độc lập.',
        '- Dùng chỉ số ảnh tự động làm **phép kiểm chéo/đối chứng**, không thay thế Ground Truth.',
        '- Dùng phép thử truy hồi ảnh gốc biến đổi để kiểm định **độ bền kỹ thuật**.',
        '- Nếu hai nhánh chọn cấu hình khác nhau, ghi nhận xung đột thay vì ép chúng thành một điểm chung.',
        '- Hiện ảnh truy vấn đều nằm trong gallery; kết quả này vẫn chỉ có giá trị khảo sát nội bộ.',
        ''])
    md=a.root/'SO_SANH_BA_HE_QUY_CHIEU.md'
    md.write_text('\n'.join(lines),encoding='utf-8')
    print('Saved:',path,md,sep='\n  ')

if __name__=='__main__':main()
