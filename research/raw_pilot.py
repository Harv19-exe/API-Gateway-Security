# VI: Thực nghiệm pilot trên JSON ATRDF gốc; đối chiếu split S0, xây mô hình và đo chỉ số.
"""Raw ATRDF pilot, not paper replication. Run from Round3 root: python -m research.raw_pilot --json ... --out ..."""
import argparse, hashlib, json, time, re, collections
from pathlib import Path
from urllib.parse import urlsplit,parse_qsl
import numpy as np,pandas as pd,torch,joblib
from research.optional_dependencies import FastText
from scipy.spatial import cKDTree
from sklearn.metrics import confusion_matrix,precision_recall_fscore_support
from research.mrg_prototype import MRGPrototype,path_key
from scripts.prepare_atrdf import stream_array,derive,FEATURES,safe_text,sha256_file
# VI: Lấy phần dữ liệu Path(__file__).resolve().parents[1] đưa vào ROOT.
ROOT=Path(__file__).resolve().parents[1]
# VI: Khởi tạo cấu trúc dữ liệu EXCLUDED chứa các trường hoặc phần tử dùng bên dưới.
EXCLUDED={'attack_tag','x-attack-tag','date','host'}
# VI: Chuẩn hóa request raw, lọc trường không được dùng làm đầu vào mô hình.
def clean(r):
 return {'method':str(r['method']).upper(),'url':str(r['url']),'body':safe_text(r.get('body')),'headers':{str(k).lower():safe_text(v) for k,v in r['headers'].items() if k.lower() not in EXCLUDED}}
# VI: Tạo khóa endpoint từ method và path chuẩn hóa.
def ep(r):
 return (r['method'],tuple(path_key(s) for s in urlsplit(r['url']).path.split('/') if s))
# VI: Tách nội dung thành token theo biểu thức của module.
def lex(s):return re.findall(r'[a-zA-Z]+|\d+|[^\w\s]',s.lower())[:128]
# VI: Biến nội dung request thành token cho bước vector hóa; áp dụng quy tắc của module hiện tại.
def tokens(r):
 u=urlsplit(r['url']); t=['method_'+r['method']]+lex(u.path)
 for k,v in parse_qsl(u.query,keep_blank_values=True):t+=['query_'+k.lower()]+lex(v)
 for k,v in sorted(r['headers'].items()):t+=['header_'+k]+lex(v)
 t+=lex(r['body']);return t[:512] or ['empty']
# VI: Tính chỉ số phân loại và thống kê theo loại tấn công.
def metric(y,p,typ):
 tn,fp,fn,tp=map(int,confusion_matrix(y,p,labels=[0,1]).ravel());pr,rc,f1,_=precision_recall_fscore_support(y,p,average='binary',zero_division=0)
 return {'n':len(y),'precision':float(pr),'recall':float(rc),'f1':float(f1),'fpr':fp/(fp+tn),'tn':tn,'fp':fp,'fn':fn,'tp':tp,'by_attack':{k:{'n':int((typ==k).sum()),'recall':float(np.mean(p[typ==k]))} for k in sorted(set(typ)-{''})}}
# VI: Điểm vào thực thi: đọc cấu hình, chạy quy trình của module và lưu kết quả/bằng chứng.
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--json',required=True,type=Path);ap.add_argument('--out',required=True,type=Path);args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);rng=np.random.default_rng(42)
 # VI: Tính csv từ ROOT / 'data/processed/atrdf_dataset4_s0.csv'. Đọc dữ liệu/cấu hình lưu trữ vào d bằng pd.read_csv. Đọc dữ liệu/cấu hình lưu trữ vào sp bằng json.loads. Xác minh điều kiện sha256_file(csv) == sp['source_sha256']; nếu sai, dừng kiểm thử hoặc thí nghiệm.
 csv=ROOT/'data/processed/atrdf_dataset4_s0.csv'; d=pd.read_csv(csv,keep_default_na=False);sp=json.loads((ROOT/'results/real/s0_dataset4/split_indices.json').read_text());assert sha256_file(csv)==sp['source_sha256'];spl=sp['split_indices'];tr=np.array(spl['train']);tr=tr[d.label.iloc[tr].to_numpy()=='normal'];tr=np.sort(rng.choice(tr,6000,replace=False));va=np.sort(rng.choice(spl['validation'],3000,replace=False));te=np.sort(rng.choice(spl['test'],8000,replace=False));wanted=set(np.concatenate([tr,va,te]));rows={};count=0
 # VI: Xác minh điều kiện not (set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te)); nếu sai, dừng kiểm thử hoặc thí nghiệm.
 assert not (set(tr)&set(va) or set(tr)&set(te) or set(va)&set(te));
 for i,obj in enumerate(stream_array(args.json)):
  # VI: Cập nhật count bằng giá trị 1 theo phép Add.
  count+=1
  if i not in wanted:continue
  # VI: Lấy phần dữ liệu obj['request'] đưa vào r. Tính label từ 'attack' if 'Attack_Tag' in r else 'normal'. Xác minh điều kiện label == d.label.iloc[i]; nếu sai, dừng kiểm thử hoặc thí nghiệm. Xác minh điều kiện safe_text(r.get('Attack_Tag')) == d.attack_type.iloc[i]; nếu sai, dừng kiểm thử hoặc thí nghiệm.
  r=obj['request'];label='attack' if 'Attack_Tag' in r else 'normal';assert label==d.label.iloc[i];assert safe_text(r.get('Attack_Tag'))==d.attack_type.iloc[i]; assert all(v==d[k].iloc[i] for k,v in derive(obj).items()),i
  rows[i]=clean(r)
 assert count==len(d) and len(rows)==len(wanted); print('matched rows',len(rows),'raw total',count,flush=True)
 train=[rows[i] for i in tr]; val=[rows[i] for i in va]; test=[rows[i] for i in te];yva=(d.label.iloc[va]=='attack').to_numpy();y=(d.label.iloc[te]=='attack').to_numpy();typ=d.attack_type.iloc[te].to_numpy();start=time.perf_counter()
 m=MRGPrototype();loss=m.fit(train); print('AE trained',loss[0],loss[-1],flush=True)
 # VI: Tính điểm lỗi tái tạo của Autoencoder.
 def ae(rows):
  # VI: Khởi tạo cấu trúc dữ liệu errs chứa các trường hoặc phần tử dùng bên dưới.
  errs=[]
  with torch.no_grad():
   for j in range(0,len(rows),256):
    x=m.vector(rows[j:j+256]);errs.extend(((m.ae(x)-x)**2).mean(1).numpy())
  return np.array(errs)
 # VI: Tính điểm cấu trúc request.
 def struct(rows):return np.array([not m.tree.check(r)[0] for r in rows])
 av,at=ae(val),ae(test);sv,st=struct(val),struct(test); ath=float(np.quantile(av[~yva],.95));print('AE threshold',ath,flush=True)
 ft=FastText(sentences=[tokens(r) for r in train],vector_size=32,window=5,epochs=5,sg=0,min_count=2,workers=1,seed=42,bucket=20000)
 # VI: Vector hóa token theo embedding đã học.
 def vec(r):
  x=np.mean([ft.wv[t] for t in tokens(r)],axis=0);return x/max(np.linalg.norm(x),1e-12)
 x=np.array([vec(r) for r in train]);groups=collections.defaultdict(list)
 for i,r in enumerate(train):groups[ep(r)].append(i)
 global_tree=cKDTree(x); trees={k:cKDTree(x[ix]) for k,ix in groups.items() if len(ix)>=3}
 # VI: Tính điểm truy hồi từ dữ liệu tham chiếu.
 def retrieval(rows,eps=.2):
  # VI: Khởi tạo cấu trúc dữ liệu out chứa các trường hoặc phần tử dùng bên dưới.
  out=[]
  for r in rows:
   tree=trees.get(ep(r),global_tree);out.append(float(tree.query(vec(r),k=3,eps=eps)[0].mean()))
  return np.array(out)
 fv=retrieval(val); fth=float(np.quantile(fv[~yva],.95));print('FT trained/calibrated',fth,flush=True);ftest=retrieval(test);exact=retrieval(test[:200],eps=0)
 # VI: Khởi tạo cấu trúc dữ liệu preds chứa các trường hoặc phần tử dùng bên dưới.
 preds={'Structure only':st,'Autoencoder only':at>ath,'MRG-inspired':st|(at>ath),'FastText + ANN':ftest>fth,'Hybrid OR':st|(at>ath)|(ftest>fth)}
 # VI: Khởi tạo cấu trúc dữ liệu vp chứa các trường hoặc phần tử dùng bên dưới.
 vp={'Structure only':sv,'Autoencoder only':av>ath,'MRG-inspired':sv|(av>ath),'FastText + ANN':fv>fth,'Hybrid OR':sv|(av>ath)|(fv>fth)}
 for name,loc in [('S0','s0_seed42'),('S1','s1')]:
  folder=ROOT/'results/current'/loc; model=joblib.load(folder/'model.joblib');mt=json.loads((folder/'metrics.json').read_text());th=mt.get('threshold',mt.get('validation_selected_threshold'));print(name,'threshold',th,flush=True)
  # VI: Tính preds[name] từ model.predict_proba(d.iloc[te][list(FEATURES)])[:, 1] >= th. Tính vp[name] từ model.predict_proba(d.iloc[va][list(FEATURES)])[:, 1] >= th.
  preds[name]=model.predict_proba(d.iloc[te][list(FEATURES)])[:,1]>=th;vp[name]=model.predict_proba(d.iloc[va][list(FEATURES)])[:,1]>=th
 # VI: Khởi tạo cấu trúc dữ liệu result chứa các trường hoặc phần tử dùng bên dưới.
 result={'scope':'Pilot on real dataset_4_train; not MRG or FT-ANN paper replication; internal retrospective sample only. Missing Attack_Tag presumed benign; challenge validation excluded.','raw_sha256':sha256_file(args.json),'seed':42,'train_normal':len(tr),'validation':len(va),'validation_attack':int(yva.sum()),'test':len(te),'test_attack':int(y.sum()),'raw_count':count,'aligned_sample_rows':len(rows),'thresholds':{'ae':ath,'retrieval':fth,'calibration':'95th percentile of presumed-normal validation scores; fixed before evaluating test'},'feature_policy':'request-only; remove annotation headers, Host, Date; query values, header values, body tokens; no response; 512 token cap','ae_loss':[loss[0],loss[-1]],'ann':'cKDTree eps=.2, 32-d normalized local FastText vectors; global fallback for sparse endpoints; not HNSW','ann_max_abs_error_first200':float(np.max(np.abs(ftest[:200]-exact))),'elapsed_s':time.perf_counter()-start,'models':{k:metric(y,p,typ) for k,p in preds.items()},'validation_fpr':{k:float(np.mean(p[~yva])) for k,p in vp.items()},'versions':{'torch':torch.__version__,'numpy':np.__version__}}
 (args.out/'raw_pilot.json').write_text(json.dumps(result,indent=2));(args.out/'pilot_indices.json').write_text(json.dumps({'train_normal':tr.tolist(),'validation':va.tolist(),'test':te.tolist()}));print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
