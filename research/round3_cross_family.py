# VI: Đánh giá hồi cứu S0/S1 trên các family ATRDF khác, loại trùng đặc trưng.
"""Retrospective cross-family stress test, frozen models, no new tuning."""
from pathlib import Path
import json,sys,hashlib
import pandas as pd, numpy as np, joblib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from train_baseline import compute_metrics
from prepare_atrdf import FEATURES

# VI: Điểm vào thực thi: đọc cấu hình, chạy quy trình của module và lưu kết quả/bằng chứng.
def main():
    p=ROOT/'data/processed/atrdf_s0_train_only.csv';d=pd.read_csv(p); features=list(FEATURES)
    d4=d[d.source_dataset=='dataset_4']; seen=set(map(tuple,d4[features].itertuples(index=False,name=None)))
    # VI: Khởi tạo cấu trúc dữ liệu r chứa các trường hoặc phần tử dùng bên dưới.
    r={'scope':'derived ATRDF, tentative labels, cross-family subset excluding all exact dataset4 feature tuples; not external dataset or campaign-independent','source_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'dataset4_rows':len(d4),'families':{}}
    # VI: Khởi tạo cấu trúc dữ liệu mods chứa các trường hoặc phần tử dùng bên dưới.
    mods={}
    for k,folder in [('S0','s0_seed42'),('S1','s1')]:
        # VI: Tính b từ ROOT / 'results/current' / folder. Đọc dữ liệu/cấu hình lưu trữ vào m bằng joblib.load. Khởi tạo cấu trúc dữ liệu mods[k] chứa các trường hoặc phần tử dùng bên dưới.
        b=ROOT/'results/current'/folder; m=joblib.load(b/'model.joblib'); mods[k]=(m,json.loads((b/'metrics.json').read_text()).get('validation_selected_threshold' if k=='S0' else 'threshold'))
    for family, df in d[d.source_dataset!='dataset_4'].groupby('source_dataset'):
        mask=[t not in seen for t in df[features].itertuples(index=False,name=None)]; q=df.loc[mask].copy(); y=(q.label=='attack').astype(int)
        # VI: Khởi tạo cấu trúc dữ liệu out chứa các trường hoặc phần tử dùng bên dưới.
        out={'total':len(df),'retained':len(q),'excluded':len(df)-len(q),'attack':int(y.sum()),'normal':int((1-y).sum()),'models':{}}
        for k,(m,th) in mods.items():
            if not len(q) or y.nunique()<2:continue
            # VI: Lấy phần dữ liệu m.predict_proba(q[features])[:, 1] đưa vào s. Tính pred từ s >= th.
            s=m.predict_proba(q[features])[:,1]; pred=s>=th
            z=compute_metrics(y,pred,s);z['threshold']=th; z['by_attack']={str(t):{'n':int(len(g)),'recall':float(pred[q.attack_type.to_numpy()==t].mean())} for t,g in q[q.label=='attack'].groupby('attack_type')}; out['models'][k]=z
        # VI: Tính r['families'][family] từ out.
        r['families'][family]=out
    (ROOT/'results/round3/cross_family.json').write_text(json.dumps(r,indent=2)); print(json.dumps(r,indent=2))
if __name__=='__main__':main()
