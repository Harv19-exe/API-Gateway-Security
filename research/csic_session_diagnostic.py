# VI: Chẩn đoán trùng nội dung khi loại thông tin phiên; giữ payload để kiểm tra khả năng tổng quát hóa.
"""Post-hoc evaluation of frozen predictions on session-stripped content strata."""
import argparse, hashlib, json, tempfile
from pathlib import Path
import numpy as np
from research.external_protocol import FILES,load_verified,split_rows
from research.csic_verified_run import normalize
from research.csic_stability import summarize, paired, NAMES
from research.refine_hybrid import fingerprint

# VI: Tạo fingerprint phục vụ chẩn đoán khi bỏ thông tin phiên theo quy tắc đã định.
def session_key(r):
    return fingerprint({**r,'headers':{k:v for k,v in r['headers'].items() if k not in {'cookie','set-cookie','authorization'}}})

# VI: Điểm vào thực thi: đọc cấu hình, chạy quy trình của module và lưu kết quả/bằng chứng.
def main():
    # VI: Tạo bộ đọc tham số dòng lệnh a. Khai báo tùy chọn dòng lệnh cho người chạy thí nghiệm.
    a=argparse.ArgumentParser();a.add_argument('--data',type=Path,required=True);a.add_argument('--run',type=Path,required=True);a.add_argument('--split',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a=a.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        for n,(_,pin) in FILES.items():(Path(tmp)/n).write_bytes(normalize((a.data/n).read_bytes(),pin)[0])
        rows,_=load_verified(Path(tmp))
    sp,y,meta=split_rows(*rows);assert meta==json.loads(a.split.read_text());z=np.load(a.run/'paired_scores.npz');assert np.array_equal(y,z['label']);y=y.astype(bool)
    r=json.loads((a.run/'metrics.json').read_text())['models'];known_keys=set().union(*(set(map(session_key,sp[k])) for k in ('reference','rank','cal')));keys=list(map(session_key,sp['test']));seen=np.array([k in known_keys for k in keys]);pred={n:z['test_'+n]>r[n]['threshold'] for n in NAMES}
    # VI: Khởi tạo cấu trúc dữ liệu masks chứa các trường hoặc phần tử dùng bên dưới. Khởi tạo cấu trúc dữ liệu out chứa các trường hoặc phần tử dùng bên dưới.
    masks={'seen':seen,'unseen':~seen};out={'scope':'Retrospective session-stripped content groups (method + normalized text). Predictions unchanged; model trained with original headers. Not a new independent test.','counts':{k:{'normal':int((v&~y).sum()),'anomalous':int((v&y).sum())} for k,v in masks.items()},'groups':{k:{n:summarize(y,pred[n],v) for n in NAMES} for k,v in masks.items()},'paired_unseen':{n:{'normal':paired(y,pred['mrg_ft'],pred[n],~seen&~y),'anomalous':paired(y,pred['mrg_ft'],pred[n],~seen&y)} for n in NAMES[:-1]},'conflicting_content_groups':len(set(np.array(keys,dtype='object')[y])&set(np.array(keys,dtype='object')[~y])),'input_scores_sha256':hashlib.sha256((a.run/'paired_scores.npz').read_bytes()).hexdigest()}
    with a.out.open('x') as f:json.dump(out,f,indent=2)
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
