# VI: Đối chứng HistGradientBoosting cùng split S0 và ngưỡng chọn trên validation.
"""Exploratory nonlinear baseline; NOT MRG/FT-ANN. Frozen S0 split, validation threshold."""
from pathlib import Path
import sys,json,hashlib,time
import numpy as np,pandas as pd,joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score
# VI: Lấy phần dữ liệu Path(__file__).resolve().parents[1] đưa vào ROOT.
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from train_baseline import compute_metrics
from prepare_atrdf import FEATURES

# VI: Điểm vào thực thi: đọc cấu hình, chạy quy trình của module và lưu kết quả/bằng chứng.
def main():
    # VI: Tính p từ ROOT / 'data/processed/atrdf_dataset4_s0.csv'. Đọc dữ liệu/cấu hình lưu trữ vào d bằng pd.read_csv.
    p=ROOT/'data/processed/atrdf_dataset4_s0.csv'; d=pd.read_csv(p)
    # VI: Tính base từ ROOT / 'results/current/s0_seed42'. Đọc dữ liệu/cấu hình lưu trữ vào split bằng json.loads.
    base=ROOT/'results/current/s0_seed42'; split=json.loads((base/'split_indices.json').read_text())
    # VI: Xác minh điều kiện hashlib.sha256(p.read_bytes()).hexdigest() == split['source_sha256']; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert hashlib.sha256(p.read_bytes()).hexdigest()==split['source_sha256']
    tr,va,te=[split['split_indices'][k] for k in ('train','validation','test')]
    x=d[list(FEATURES)]; y=(d.label=='attack').astype(int)
    cats=['http_method','endpoint_category']; nums=[k for k in FEATURES if k not in cats]
    model=Pipeline([('prep',ColumnTransformer([('numeric',SimpleImputer(strategy='median'),nums),('categorical',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cats)])),('model',HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=31,learning_rate=.1,class_weight='balanced',random_state=42,early_stopping=False))])
    t=time.perf_counter();model.fit(x.iloc[tr],y.iloc[tr]);fit=time.perf_counter()-t
    # VI: Lấy phần dữ liệu model.predict_proba(x.iloc[va])[:, 1] đưa vào sv. Lấy phần dữ liệu model.predict_proba(x.iloc[te])[:, 1] đưa vào st.
    sv=model.predict_proba(x.iloc[va])[:,1]; st=model.predict_proba(x.iloc[te])[:,1]
    # VI: Tạo hoặc biến đổi dữ liệu số ts bằng np.round.
    ts=np.round(np.arange(.05,.951,.025),3)
    th=float(max(ts,key=lambda t:(f1_score(y.iloc[va],sv>=t,zero_division=0),float(t))))
    # VI: Khởi tạo cấu trúc dữ liệu by chứa các trường hoặc phần tử dùng bên dưới. Tính pred từ st >= th.
    by={};pred=st>=th
    for typ in sorted(d.attack_type.dropna().unique()):
        # VI: Tính mask từ (d.iloc[te].attack_type == typ).to_numpy() & (y.iloc[te].to_numpy() == 1).
        mask=(d.iloc[te].attack_type==typ).to_numpy() & (y.iloc[te].to_numpy()==1)
        # VI: Khởi tạo cấu trúc dữ liệu by[typ] chứa các trường hoặc phần tử dùng bên dưới.
        by[typ]={'n':int(mask.sum()),'recall':float(pred[mask].mean())}
    # VI: Khởi tạo cấu trúc dữ liệu r chứa các trường hoặc phần tử dùng bên dưới.
    r={'status':'EXPLORATORY_S1_NOT_MRG','source_sha256':split['source_sha256'],'features':list(FEATURES),'seed':42,'split':'frozen S0 seed42','threshold':th,'fit_seconds':fit,'validation':compute_metrics(y.iloc[va],sv>=th,sv),'test':compute_metrics(y.iloc[te],pred,st),'test_recall_by_attack_type':by,'warning':'Same previously reported internal test; retrospective exploration, not independent validation. Missing tags assumed normal.'}
    # VI: Tính out từ ROOT / 'results/current/s1'. Tạo thư mục chứa dữ liệu hoặc kết quả cần ghi. Lưu đầu ra/bằng chứng bằng (out / 'metrics.json').write_text. Lưu đầu ra/bằng chứng bằng joblib.dump.
    out=ROOT/'results/current/s1';out.mkdir(parents=True,exist_ok=True);(out/'metrics.json').write_text(json.dumps(r,indent=2));joblib.dump(model,out/'model.joblib');print(json.dumps(r,indent=2))
if __name__=='__main__':main()
