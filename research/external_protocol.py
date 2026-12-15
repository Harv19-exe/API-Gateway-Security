# VI: Protocol CSIC khóa trước: kiểm tra checksum, tách reference/rank/calibration/test, so sánh bốn mô hình normal-only.
"""Frozen CSIC protocol; independent corpus with normal-only local adaptation."""
import argparse, hashlib, json, re
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, average_precision_score
from research.optional_dependencies import FastText
from research.endpoint_fewshot import CosineIndex
from research.refine_hybrid import payload,lex
from research.mrg_prototype import MRGPrototype
import torch
# VI: Khởi tạo cấu trúc dữ liệu FILES chứa các trường hoặc phần tử dùng bên dưới.
FILES={'normalTrafficTraining.txt':(36000,'80dc393c73afd08df28351e1470e3bbf'),'normalTrafficTest.txt':(36000,'475d761acdb349a5d2e5404e9f3a4ebb'),'anomalousTrafficTest.txt':(25065,'d03503ed45d198b4cebdefec1f540131')}
START=re.compile(r'(?m)^(GET|POST|PUT|DELETE|HEAD|OPTIONS|PATCH|CONNECT|TRACE) ([^\n]+?) HTTP/1\.[01][ \t]*$')
# VI: Đặt giá trị ban đầu/cấu hình SEED = 42. Đặt giá trị ban đầu/cấu hình BUDGET = 0.01.
SEED=42; BUDGET=.01

# VI: Tách HTTP dump theo request line; chuẩn hóa header và lấy body, loại header nhãn/thời gian.
def parse_dump(raw):
    s=raw.decode('latin-1').replace('\r\n','\n').replace('\r','\n');m=list(START.finditer(s));rows=[]
    if not m or s[:m[0].start()].strip():raise ValueError('invalid HTTP dump')
    for i,a in enumerate(m):
        chunk=s[a.end():m[i+1].start() if i+1<len(m) else len(s)].removeprefix('\n');head,sep,body=chunk.partition('\n\n');h={}
        for line in head.splitlines():
            if not line.strip():continue
            k,c,v=line.partition(':')
            if not c or not re.fullmatch(r'[!#$%&\'*+.^_`|~0-9A-Za-z-]+',k):raise ValueError(f'malformed header at request {i}')
            k=k.lower();h[k]=(h[k]+' '+v.strip()) if k in h else v.strip()
        h={k:v for k,v in h.items() if k not in {'attack_tag','x-attack-tag','date'}}
        # VI: Bổ sung dữ liệu vào cấu trúc bằng rows.append.
        rows.append({'method':a.group(1),'url':a.group(2),'headers':h,'body':body.rstrip('\n') if sep else ''})
    return rows

# VI: Tạo fingerprint SHA-256 xác định từ JSON có thứ tự khóa ổn định.
def digest(r):return hashlib.sha256(json.dumps(r,sort_keys=True,ensure_ascii=True).encode()).hexdigest()
# VI: Loại trùng/xung đột nhãn và overlap train-test; chia reference, rank, calibration bằng seed khóa.
def split_rows(train,normal,abnormal,reference=6000,rank=3000,cal=3000):
    # VI: Khử trùng theo hash từng tập, xác định xung đột normal/abnormal và giao với train.
    tr,no,ab=({digest(r):r for r in rows} for rows in (train,normal,abnormal));conflict=set(no)&set(ab);overlap=(set(no)|set(ab))&set(tr)
    # VI: Loại các hash xung đột/overlap, sắp xếp rồi lấy permutation train bằng seed khóa.
    n=sorted(set(no)-conflict-overlap);a=sorted(set(ab)-conflict-overlap);ids=np.random.default_rng(SEED).permutation(sorted(tr));total=reference+rank+cal
    if len(ids)<total or not n or not a:raise ValueError('insufficient disjoint data; stop')
    # VI: Chia 6000 reference, 3000 rank, 3000 calibration; test không tham gia học.
    sp={'reference':[tr[i] for i in ids[:reference]],'rank':[tr[i] for i in ids[reference:reference+rank]],'cal':[tr[i] for i in ids[reference+rank:total]],'test':[no[i] for i in n]+[ab[i] for i in a]}
    return sp,np.array([0]*len(n)+[1]*len(a)),{'raw_counts':[len(train),len(normal),len(abnormal)],'unique_counts':[len(tr),len(no),len(ab)],'conflicts':len(conflict),'train_overlap':len(overlap),'test_counts':[len(n),len(a)],'fingerprints':{k:[digest(r) for r in v] for k,v in sp.items()}}

# VI: Chọn thống kê thứ tự trên điểm normal calibration sao cho quy tắc lớn hơn ngưỡng tuân thủ ngân sách FPR.
def threshold(s):
    # VI: Tạo hoặc biến đổi dữ liệu số a bằng np.sort.
    a=np.sort(np.asarray(s,float))
    if not len(a) or not np.isfinite(a).all():raise ValueError('invalid calibration')
    return float(a[len(a)-int(np.floor(BUDGET*len(a)))-1])
# VI: Quy đổi điểm thành tỷ lệ điểm tham chiếu nhỏ hơn nó; dùng left để xử lý đồng hạng bảo thủ.
def ranks(ref,v):return np.searchsorted(np.sort(ref),v,side='left')/len(ref)
# VI: Tính confusion matrix, FPR, Recall, Precision, F1 và PR-AUC theo dự đoán từ ngưỡng.
def metrics(y,s,t):
    tn,fp,fn,tp=map(int,confusion_matrix(y,s>t,labels=[0,1]).ravel());return {'tn':tn,'fp':fp,'fn':fn,'tp':tp,'fpr':fp/(fp+tn),'recall':tp/(tp+fn),'f1':2*tp/max(1,2*tp+fp+fn),'precision':tp/max(1,tp+fp),'pr_auc':float(average_precision_score(y,s))}
# VI: Học bốn nhánh trên cùng reference normal; chấm rank/cal/test, hiệu chỉnh trên cal và đo test.
def run_models(sp,y,backend='exact'):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);ref=sp['reference'];names=('rank','cal','test');texts={k:[payload(r,True) for r in v] for k,v in sp.items()};tokens={k:[lex(t) or ['empty'] for t in v] for k,v in texts.items()}
    # VI: Học FastText CBOW 100 chiều chỉ trên reference normal.
    ft=FastText(sentences=tokens['reference'],vector_size=100,window=5,epochs=5,sg=0,min_count=1,workers=1,seed=SEED,bucket=20000,alpha=.05)
    # VI: Tính vec từ lambda ts: np.asarray([np.mean([ft.wv[t] for t in v], axis=0) for v in ts], np.float32).
    vec=lambda ts:np.asarray([np.mean([ft.wv[t] for t in v],axis=0) for v in ts],np.float32)
    # VI: Khởi tạo chỉ mục embedding, TF-IDF char n-gram và MRG trên cùng reference.
    idx=CosineIndex(vec(tokens['reference']),backend);char=TfidfVectorizer(analyzer='char',ngram_range=(2,4),min_df=1,max_features=30000,sublinear_tf=True,dtype=np.float32);cv=char.fit_transform(texts['reference']);m=MRGPrototype();m.fit(ref);scores={}
    for k in names:
        vv=vec(tokens[k]);xx=char.transform(texts[k]);rr=sp[k];ft_s=[];cs=[];ae=[]
        for i in range(0,len(rr),128):
            # VI: Đo khoảng cách cosine trung bình 3 láng giềng FastText; so TF-IDF theo 3 điểm tương đồng cao nhất.
            ft_s.extend(idx.query(vv[i:i+128],k=3)[1].mean(axis=1));sim=(xx[i:i+128]@cv.T).toarray();n=min(3,len(ref));cs.extend(1-np.partition(sim,-n,axis=1)[:,-n:].mean(axis=1))
            with torch.no_grad():
                # VI: Tính MSE giữa vector đã băm và vector Autoencoder tái tạo, không cập nhật gradient.
                x=m.vector(rr[i:i+128]);ae.extend(((m.ae(x)-x)**2).mean(1).numpy())
        # VI: Khởi tạo cấu trúc dữ liệu scores[k] chứa các trường hoặc phần tử dùng bên dưới.
        scores[k]={'ft':np.asarray(ft_s),'char':np.asarray(cs),'ae':np.asarray(ae),'structure':np.asarray([not m.tree.check(r)[0] for r in rr],float)}
    for k in names:
        # VI: Đưa AE, cấu trúc và FastText về rank cùng thang; lấy max để tạo MRG và Hybrid.
        s=scores[k];r=scores['rank'];s['mrg']=np.maximum(ranks(r['ae'],s['ae']),ranks(r['structure'],s['structure']));s['mrg_ft']=np.maximum(s['mrg'],ranks(r['ft'],s['ft']))
    # VI: Khởi tạo cấu trúc dữ liệu out chứa các trường hoặc phần tử dùng bên dưới.
    out={}
    for k in ('char','ft','mrg','mrg_ft'):
        # VI: Khóa ngưỡng bằng calibration normal, sau đó tính metrics trên test.
        t=threshold(scores['cal'][k]);out[k]={'threshold':t,'cal_fpr':float(np.mean(scores['cal'][k]>t)),'test':metrics(y,scores['test'][k],t)}
    return out

# VI: Kiểm tra checksum MD5 và số request từng file, lưu SHA-256 để truy vết.
def load_verified(d):
    # VI: Khởi tạo cấu trúc dữ liệu rows chứa các trường hoặc phần tử dùng bên dưới. Khởi tạo cấu trúc dữ liệu checks chứa các trường hoặc phần tử dùng bên dưới.
    rows=[];checks={}
    for name,(count,md5) in FILES.items():
        # VI: Tính p từ d / name.
        p=d/name
        if not p.is_file():p=d/('csic_2010_'+name)
        # VI: Đọc dữ liệu/cấu hình lưu trữ vào raw bằng p.read_bytes. Tính dấu kiểm tra nội dung cho actual bằng hashlib.md5(raw).hexdigest.
        raw=p.read_bytes();actual=hashlib.md5(raw).hexdigest()
        if actual!=md5:raise ValueError(f'{name}: MD5 mismatch; provenance review required')
        r=parse_dump(raw)
        if len(r)!=count:raise ValueError(f'{name}: count {len(r)} != {count}; parser review required')
        # VI: Bổ sung dữ liệu vào cấu trúc bằng rows.append. Khởi tạo cấu trúc dữ liệu checks[name] chứa các trường hoặc phần tử dùng bên dưới.
        rows.append(r);checks[name]={'md5':actual,'sha256':hashlib.sha256(raw).hexdigest(),'count':count}
    return rows,checks

# VI: Điểm vào thực thi: đọc cấu hình, chạy quy trình của module và lưu kết quả/bằng chứng.
def main():
    # VI: Tạo bộ đọc tham số dòng lệnh p. Khai báo tùy chọn dòng lệnh cho người chạy thí nghiệm.
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--backend',choices=['exact','hnsw'],default='exact');a=p.parse_args()
    if a.out.exists():raise SystemExit('output exists; no overwrite')
    rows,c=load_verified(a.data);sp,y,meta=split_rows(*rows);out=run_models(sp,y,a.backend);a.out.mkdir(parents=True,exist_ok=False);(a.out/'split.json').write_text(json.dumps(meta));(a.out/'metrics.json').write_text(json.dumps({'scope':'CSIC normal-only local adaptation; deduplicated test; not zero-shot or paper reproduction','seed':SEED,'backend':a.backend,'input':c,'models':out},indent=2))
if __name__=='__main__':main()
