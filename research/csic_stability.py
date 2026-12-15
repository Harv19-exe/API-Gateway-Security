# VI: Tái lập benchmark CSIC, đối chiếu confusion matrix, phân nhóm nội dung và lưu dự đoán.
"""Instrument frozen CSIC v1; post-hoc diagnostics, no tuning."""
import argparse, hashlib, json, platform, sys, tempfile, time
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scipy.stats import binomtest
from research import external_protocol as p
from research.csic_verified_run import normalize
from research.external_gate import assess
from research.refine_hybrid import payload
# VI: Khởi tạo cấu trúc dữ liệu NAMES chứa các trường hoặc phần tử dùng bên dưới.
NAMES=('char','ft','mrg','mrg_ft')
# VI: Tính SHA-256 của tệp làm bằng chứng.
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
# VI: Tạo khóa nội dung đã chuẩn hóa để phân nhóm request đã gặp/chưa gặp.
def content_key(r):return hashlib.sha256(payload(r,True).encode()).hexdigest()
# VI: Tổng hợp kết quả theo nhóm dữ liệu; tính chỉ số từ số đếm.
def summarize(y,pred,mask):
    # VI: Lấy phần dữ liệu np.asarray(y, bool)[mask] đưa vào y. Lấy phần dữ liệu np.asarray(pred, bool)[mask] đưa vào pred.
    y=np.asarray(y,bool)[mask]; pred=np.asarray(pred,bool)[mask]
    tn=int((~y&~pred).sum());fp=int((~y&pred).sum());fn=int((y&~pred).sum());tp=int((y&pred).sum())
    return dict(n=len(y),tn=tn,fp=fp,fn=fn,tp=tp,fpr=fp/(tn+fp) if tn+fp else None,recall=tp/(tp+fn) if tp+fn else None,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None)
# VI: Đối chiếu dự đoán từng mẫu giữa hai mô hình.
def paired(y,a,b,mask):
    # VI: Lấy phần dữ liệu np.asarray(y, bool)[mask] đưa vào y. Tính a từ np.asarray(a, bool)[mask] == y. Tính b từ np.asarray(b, bool)[mask] == y.
    y=np.asarray(y,bool)[mask];a=np.asarray(a,bool)[mask]==y;b=np.asarray(b,bool)[mask]==y
    x=int((a&~b).sum());z=int((~a&b).sum())
    return {'candidate_only_correct':x,'baseline_only_correct':z,'discordant':x+z,'mcnemar_exact_p_descriptive':float(binomtest(x,x+z,.5).pvalue) if x+z else 1.0}
# VI: Đối chiếu chỉ số lần chạy lại với checkpoint để phát hiện sai lệch.
def compare_metrics(a,b):
    return {n:{'confusion_equal':all(a[n]['test'][k]==b[n]['test'][k] for k in ('tn','fp','fn','tp')),'threshold_delta':a[n]['threshold']-b[n]['threshold'],'pr_auc_delta':a[n]['test']['pr_auc']-b[n]['test']['pr_auc']} for n in NAMES}
# VI: Điểm vào thực thi: đọc cấu hình, chạy quy trình của module và lưu kết quả/bằng chứng.
def main():
    # VI: Tạo bộ đọc tham số dòng lệnh ap. Khai báo tùy chọn dòng lệnh cho người chạy thí nghiệm.
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--data',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--prior',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    # VI: Ghi mốc đồng hồ start để đo thời gian. Khởi tạo cấu trúc dữ liệu provenance chứa các trường hoặc phần tử dùng bên dưới.
    start=time.perf_counter();provenance={}
    with tempfile.TemporaryDirectory() as td:
        for name,(_,pin) in p.FILES.items():
            raw=(a.data/name).read_bytes();fixed,how=normalize(raw,pin);(Path(td)/name).write_bytes(fixed);provenance[name]={'uploaded_sha256':hashlib.sha256(raw).hexdigest(),'verified_sha256':hashlib.sha256(fixed).hexdigest(),'verified_md5':pin,'normalization':how}
        rows,checks=p.load_verified(Path(td))
    sp,y,meta=p.split_rows(*rows);prior=json.loads((a.prior/'metrics.json').read_text());assert meta==json.loads((a.prior/'split.json').read_text()),'split mismatch'
    print('R26: verified input; frozen split identical',flush=True)
    seen=set().union(*(set(map(content_key,sp[k])) for k in ('reference','rank','cal')));keys=list(map(content_key,sp['test']));known=np.array([k in seen for k in keys]);y=np.asarray(y,bool)
    print('R27: scoring frozen model with paired capture',flush=True)
    # VI: Khởi tạo cấu trúc dữ liệu captured chứa các trường hoặc phần tử dùng bên dưới. Khởi tạo cấu trúc dữ liệu cal chứa các trường hoặc phần tử dùng bên dưới. Tính old_metrics từ p.metrics. Tính old_threshold từ p.threshold.
    captured=[];cal=[];old_metrics=p.metrics;old_threshold=p.threshold
    # VI: Thu thập điểm hoặc dự đoán ở lần chạy để lưu bằng chứng.
    def capture(y,s,t):
        captured.append(np.array(s,copy=True));return old_metrics(y,s,t)
    # VI: Ghi nhận dữ liệu hiệu chỉnh dùng trong lần chạy tái lập.
    def capture_cal(s):
        cal.append(np.array(s,copy=True));return old_threshold(s)
    with patch.object(p,'metrics',capture),patch.object(p,'threshold',capture_cal):out=p.run_models(sp,y,'exact')
    # VI: Xác minh điều kiện len(captured) == len(cal) == len(NAMES); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert len(captured)==len(cal)==len(NAMES)
    receipt={'scope':'Frozen CSIC v1 replay; instrumented; not new independent test','seed':p.SEED,'backend':'exact','input':checks,'models':out};gate=assess(receipt,meta);replay=compare_metrics(out,prior['models']);pred={k:s>out[k]['threshold'] for k,s in zip(NAMES,captured)}
    masks={'all':np.ones(len(y),bool),'content_seen':known,'content_unseen':~known};groups={k:{n:summarize(y,pred[n],mask) for n in NAMES} for k,mask in masks.items()}
    comparisons={n:{k:paired(y,pred['mrg_ft'],pred[n],mask) for k,mask in {'normal':~y,'anomalous':y,'unseen_anomalous':~known&y,'unseen_normal':~known&~y}.items()} for n in NAMES[:-1]}
    # VI: Khởi tạo cấu trúc dữ liệu diagnostic chứa các trường hoặc phần tử dùng bên dưới.
    diagnostic={'scope':'Post-hoc stratification on same CSIC test; no training, threshold or split changes. Exact text equality only; not independent holdout. Paired p-values descriptive because request rows are correlated.','seen_counts':{'normal':int((known&~y).sum()),'anomalous':int((known&y).sum())},'unique_test_content':len(set(keys)),'content_conflicts':len(set(np.array(keys)[y])&set(np.array(keys)[~y])),'subgroups':groups,'paired':comparisons,'replay':replay,'gate':gate,'decision':'NO_GO: no threshold tuning on inspected test; require prospective holdout and HNSW verification.'}
    np.savez_compressed(a.out/'paired_scores.npz',label=y,seen_content=known,**{f'test_{k}':s for k,s in zip(NAMES,captured)},**{f'cal_{k}':s for k,s in zip(NAMES,cal)})
    for name,obj in [('metrics',receipt),('diagnostic',diagnostic),('input_provenance',provenance),('execution',{'command':sys.argv,'python':platform.python_version(),'platform':platform.platform(),'elapsed_seconds':time.perf_counter()-start,'source_sha256':{str(x):sha(x) for x in [Path(__file__),Path(p.__file__)]},'prior_metrics_sha256':sha(a.prior/'metrics.json'),'prior_split_sha256':sha(a.prior/'split.json'),'paired_scores_sha256':sha(a.out/'paired_scores.npz')})]:(a.out/(name+'.json')).write_text(json.dumps(obj,indent=2))
    print('R28: saved paired scores, replay comparison, subgroup metrics, gate',flush=True);print(json.dumps({'replay':replay,'groups':groups,'decision':diagnostic['decision']},indent=2),flush=True)
if __name__=='__main__':main()
