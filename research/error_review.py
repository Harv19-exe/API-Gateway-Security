# VI: Phân tích lỗi và nhóm đặc trưng xung đột của S0/S1.
"""Retrospective LOG4J error analysis on frozen test; no payload reconstruction."""
from pathlib import Path
import sys,json,hashlib,joblib
import pandas as pd,numpy as np
# VI: Lấy phần dữ liệu Path(__file__).resolve().parents[1] đưa vào ROOT.
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from prepare_atrdf import FEATURES
from train_baseline import feature_fingerprints

# VI: Điểm vào thực thi: đọc cấu hình, chạy quy trình của module và lưu kết quả/bằng chứng.
def main():
    # VI: Tính base từ ROOT / 'results/current'. Tính p từ ROOT / 'data/processed/atrdf_dataset4_s0.csv'. Đọc dữ liệu/cấu hình lưu trữ vào split bằng json.loads. Xác minh điều kiện hashlib.sha256(p.read_bytes()).hexdigest() == split['source_sha256']; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    base=ROOT/'results/current';p=ROOT/'data/processed/atrdf_dataset4_s0.csv';split=json.loads((base/'s0_seed42/split_indices.json').read_text()); assert hashlib.sha256(p.read_bytes()).hexdigest()==split['source_sha256']
    d=pd.read_csv(p).iloc[split['split_indices']['test']].copy();x=d[list(FEATURES)];is_attack=(d.label=='attack').to_numpy();log=(d.attack_type=='LOG4J').to_numpy();fps=feature_fingerprints(x)
    # VI: Tạo hoặc biến đổi dữ liệu số counts bằng pd.DataFrame({'fp': fps, 'y': is_attack}).groupby('fp').y.agg. Lấy phần dữ liệu counts[(counts['sum'] > 0) & (counts['sum'] < counts['count'])] đưa vào mixed.
    counts=pd.DataFrame({'fp':fps,'y':is_attack}).groupby('fp').y.agg(['sum','count']);mixed=counts[(counts['sum']>0)&(counts['sum']<counts['count'])]
    # VI: Khởi tạo cấu trúc dữ liệu out chứa các trường hoặc phần tử dùng bên dưới.
    out={'test_rows':len(d),'log4j_rows':int(log.sum()),'mixed_label_feature_groups':int(len(mixed)),'rows_in_mixed_groups':int(mixed['count'].sum()),'minimum_errors_for_any_deterministic_classifier_on_these_exact_features':int(np.minimum(mixed['sum'],mixed['count']-mixed['sum']).sum()),'models':{},'warning':'Mixed groups use provisional labels. Lower bound is retrospective diagnostic, not an achievable generalization metric. No raw payloads, so obfuscation cannot be attributed to individual rows.'}
    for name,folder,threshold_key in [('S0','s0_seed42','validation_selected_threshold'),('S1','s1','threshold')]:
        # VI: Tính q từ base / folder. Đọc dữ liệu/cấu hình lưu trữ vào m bằng joblib.load. Đọc dữ liệu/cấu hình lưu trữ vào metric bằng json.loads. Tính pred từ m.predict_proba(x)[:, 1] >= metric[threshold_key].
        q=base/folder;m=joblib.load(q/'model.joblib');metric=json.loads((q/'metrics.json').read_text());pred=m.predict_proba(x)[:,1]>=metric[threshold_key];fn=log & ~pred;hit=log & pred
        # VI: Khởi tạo cấu trúc dữ liệu out['models'][name] chứa các trường hoặc phần tử dùng bên dưới.
        out['models'][name]={'log4j_tp':int(hit.sum()),'log4j_fn':int(fn.sum()),'all_fn':int((is_attack&~pred).sum()),'false_positive':int((~is_attack&pred).sum()),'log4j_fn_endpoint_counts':{str(k):int(v) for k,v in d.loc[fn,'endpoint_category'].value_counts().items()},'log4j_fn_rows_in_mixed_groups':int((fn & np.isin(fps,mixed.index)).sum())}
    (base/'error_review.json').write_text(json.dumps(out,indent=2),encoding='utf8');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
