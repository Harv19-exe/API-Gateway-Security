# VI: So sánh cây Map/Reduce với typed trie trên dữ liệu ATRDF đã đối chiếu.
"""Evaluate only the structural branch on the exact adaptive partition; no AE claim."""
import argparse,json,time
from pathlib import Path
import numpy as np,pandas as pd
from research.map_reduce_schema import MapReduceSchema
from research.mrg_prototype import ReducedTree
from research.raw_pilot import clean,metric
from scripts.prepare_atrdf import stream_array,sha256_file,derive,safe_text
# VI: Lấy phần dữ liệu Path(__file__).resolve().parents[1] đưa vào ROOT.
ROOT=Path(__file__).resolve().parents[1]
# VI: Điểm vào thực thi: đọc cấu hình, chạy quy trình của module và lưu kết quả/bằng chứng.
def main():
    p=argparse.ArgumentParser();p.add_argument('--json',type=Path,required=True);p.add_argument('--adaptive-dir',type=Path,required=True);a=p.parse_args();out=a.adaptive_dir/'schema_metrics.json'
    if out.exists():raise FileExistsError(out)
    # VI: Đọc dữ liệu/cấu hình lưu trữ vào m bằng json.loads. Đọc dữ liệu/cấu hình lưu trữ vào ix bằng json.loads. Xác minh điều kiện sha256_file(a.json) == m['hashes']['4']; nếu sai, dừng kiểm thử hoặc thí nghiệm. Đọc dữ liệu/cấu hình lưu trữ vào df bằng pd.read_csv.
    m=json.loads((a.adaptive_dir/'metrics.json').read_text());ix=json.loads((a.adaptive_dir/'indices.json').read_text());assert sha256_file(a.json)==m['hashes']['4'];df=pd.read_csv(ROOT/'data/processed/atrdf_dataset4_s0.csv',keep_default_na=False);wanted=set(ix['reference']+ix['test']);rows={};t=time.perf_counter()
    for i,obj in enumerate(stream_array(a.json)):
        if i not in wanted:continue
        assert all(v==df[k].iloc[i] for k,v in derive(obj).items());assert safe_text(obj['request'].get('Attack_Tag'))==df.attack_type.iloc[i];rows[i]=clean(obj['request'])
    assert len(rows)==len(wanted);ref=[rows[i] for i in ix['reference']];test=[rows[i] for i in ix['test']];y=(df.label.iloc[ix['test']]=='attack').to_numpy();typ=df.attack_type.iloc[ix['test']].to_numpy();assert all(df.label.iloc[ix['reference']]=='normal')
    # VI: Học hoặc biến đổi dữ liệu bằng ReducedTree().fit; lưu kết quả vào old. Học hoặc biến đổi dữ liệu bằng MapReduceSchema().fit; lưu kết quả vào new. Khởi tạo cấu trúc dữ liệu models chứa các trường hoặc phần tử dùng bên dưới.
    old=ReducedTree().fit(ref);new=MapReduceSchema().fit(ref);models={}
    for name,model in [('Direct typed trie',old),('Two-stage map/reduce',new)]:
        pred=np.array([not model.check(r)[0] for r in test]);models[name]=metric(y,pred,typ)
    result={'scope':'Structural branch only; two-stage engineering reconstruction, not full MRG paper; fixed min_support=1; no tuning','graph':new.stats(),'models':models,'elapsed_s':time.perf_counter()-t};out.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
