# VI: Soft Structure, chuẩn hóa payload có giới hạn, FastText retrieval và score fusion có hiệu chỉnh.
"""Defensive experiment: soft structural evidence and calibrated fusion. Not a paper replication."""
import argparse, collections, hashlib, json, time, platform
from pathlib import Path
from urllib.parse import urlsplit, unquote
import numpy as np, pandas as pd, torch, joblib, sklearn, scipy
from research.optional_dependencies import gensim_version
from research.optional_dependencies import FastText
from scipy.spatial import cKDTree
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score
from research.mrg_prototype import MRGPrototype, kind, parse
from research.raw_pilot import clean, ep, lex, metric
from scripts.prepare_atrdf import stream_array, derive, FEATURES, sha256_file, safe_text
# VI: Lấy phần dữ liệu Path(__file__).resolve().parents[1] đưa vào ROOT.
ROOT=Path(__file__).resolve().parents[1]
# VI: Khởi tạo cấu trúc dữ liệu CONTENT_HEADERS chứa các trường hoặc phần tử dùng bên dưới.
CONTENT_HEADERS={'cookie','set-cookie','content-type','authorization','referer','x-forwarded-for'}

# VI: Giới hạn độ dài; nếu bật recursive, giải mã URL tối đa hai lần và duyệt JSON có giới hạn độ sâu/số phần tử.
def normalize_text(s, recursive=False):
    # VI: Lấy phần dữ liệu s[:4096] đưa vào s.
    s=s[:4096]
    if not recursive:return s
    # VI: Tính cur từ s.
    cur=s
    for _ in range(2):
        nxt=unquote(cur,errors='replace')
        if nxt==cur:break
        # VI: Lấy phần dữ liệu nxt[:4096] đưa vào cur.
        cur=nxt[:4096]
    # VI: Tính pieces từ [s] if cur == s else [s, cur].
    pieces=[s] if cur==s else [s,cur]
    if cur.lstrip().startswith(('{','[')):
        # VI: Thử thực hiện khối có thể phát sinh lỗi; các nhánh except/finally xử lý hoặc dọn dẹp theo quy định.
        try:obj=json.loads(cur)
        except (ValueError,RecursionError):obj=None
        # VI: Khởi tạo cấu trúc dữ liệu todo chứa các trường hoặc phần tử dùng bên dưới. Đặt giá trị ban đầu/cấu hình seen = 0.
        todo=[(obj,0)];seen=0
        # VI: Lặp khối xử lý khi điều kiện todo and seen < 128 còn đúng.
        while todo and seen<128:
            x,d=todo.pop();seen+=1
            if d>=4:continue
            if isinstance(x,dict):
                for k,v in list(x.items())[:32]:pieces.append(str(k)[:128]);todo.append((v,d+1))
            elif isinstance(x,list):todo.extend((v,d+1) for v in x[:32])
            elif isinstance(x,str):pieces.append(unquote(x[:512],errors='replace'))
    return ' '.join(pieces)[:8192]

# VI: Ghép path, query, body và header nội dung được chọn, rồi chuẩn hóa theo cấu hình.
def payload(r,recursive=False):
    u=urlsplit(r['url']);parts=[u.path,u.query,r['body']]
    # VI: Bổ sung dữ liệu vào cấu trúc bằng parts.extend.
    parts.extend(k+' '+v for k,v in sorted(r['headers'].items()) if k in CONTENT_HEADERS)
    return ' '.join(normalize_text(p,recursive) for p in parts)[:12288]

# VI: Tạo hash nội dung đã chuẩn hóa để phát hiện trùng giữa các tập.
def fingerprint(r):return hashlib.sha256((r['method']+'\n'+payload(r,True)).encode()).digest()

# VI: Thống kê độ quen thuộc của endpoint, prefix, query và method thành đặc trưng mềm.
class SoftStructure:
    # VI: Học/thống kê từ dữ liệu tham chiếu đã truyền vào, lưu trạng thái cần cho suy luận.
    def fit(self,rows):
        self.endpoints=collections.Counter();self.params=collections.defaultdict(collections.Counter);self.prefixes=collections.Counter();self.methods=collections.Counter()
        for r in rows:
            m,p=ep(r);self.endpoints[(m,p)]+=1;self.methods[m]+=1
            for j in range(1,len(p)+1):self.prefixes[(m,p[:j])]+=1
            for k,v in parse(r)[2]:self.params[(m,p)][(k,kind(v))]+=1
        return self
    # VI: Tính điểm cho request/nhóm request theo mô hình đã học; không huấn luyện lại bằng request đang đánh giá.
    def score(self,r):
        m,p=ep(r);count=self.endpoints[(m,p)];known=self.params.get((m,p),{});q=parse(r)[2]
        return [float(count==0),sum((m,p[:j]) not in self.prefixes for j in range(1,len(p)+1))/max(1,len(p)),sum((k,kind(v)) not in known for k,v in q)/max(1,len(q)),1/(1+np.log1p(count)),float(m not in self.methods)]

# VI: Nhánh FastText và chỉ mục truy hồi, đo khoảng cách tới các mẫu tham chiếu.
class Retrieval:
    # VI: Khởi tạo tham số, trạng thái và thành phần nội bộ của đối tượng.
    def __init__(self,rows,recursive=False):
        # VI: Tính self.recursive từ recursive.
        self.recursive=recursive
        self.ft=FastText(sentences=[self.tokens(r) for r in rows],vector_size=32,window=5,epochs=5,sg=0,min_count=2,workers=1,seed=42,bucket=20000)
        x=np.array([self.vec(r) for r in rows]);self.tree=cKDTree(x);groups=collections.defaultdict(list)
        for i,r in enumerate(rows):groups[ep(r)].append(i)
        self.local={k:cKDTree(x[ix]) for k,ix in groups.items() if len(ix)>=3}
    # VI: Biến nội dung request thành token cho bước vector hóa; áp dụng quy tắc của module hiện tại.
    def tokens(self,r):return lex(payload(r,self.recursive)) or ['empty']
    # VI: Vector hóa token theo embedding đã học.
    def vec(self,r):
        v=np.mean([self.ft.wv[t] for t in self.tokens(r)],axis=0);return v/max(float(np.linalg.norm(v)),1e-12)
    # VI: Tính điểm cho request/nhóm request theo mô hình đã học; không huấn luyện lại bằng request đang đánh giá.
    def score(self,r):return float(self.local.get(ep(r),self.tree).query(self.vec(r),k=3,eps=.2)[0].mean())

# VI: Chọn ngưỡng trên validation theo ngân sách FPR và tiêu chí của thí nghiệm.
def choose_threshold(y,s,budget=.01):
    # VI: Tạo hoặc biến đổi dữ liệu số y bằng np.asarray. Tạo hoặc biến đổi dữ liệu số s bằng np.asarray.
    y=np.asarray(y,dtype=bool);s=np.asarray(s,float)
    if not y.any() or y.all() or not np.isfinite(s).all():raise ValueError('invalid calibration set')
    neg=np.sort(s[~y]);allow=int(np.floor(budget*len(neg)))
    return float(neg[max(0,len(neg)-allow-1)])

# VI: Điểm vào thực thi: đọc cấu hình, chạy quy trình của module và lưu kết quả/bằng chứng.
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--json-dir',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    t0=time.perf_counter();torch.set_num_threads(1);torch.use_deterministic_algorithms(True);rng=np.random.default_rng(2601)
    # VI: Đọc dữ liệu/cấu hình lưu trữ vào d bằng pd.read_csv. Đọc dữ liệu/cấu hình lưu trữ vào all_d bằng pd.read_csv.
    d=pd.read_csv(ROOT/'data/processed/atrdf_dataset4_s0.csv',keep_default_na=False);all_d=pd.read_csv(ROOT/'data/processed/atrdf_s0_train_only.csv',keep_default_na=False)
    # VI: Đọc dữ liệu/cấu hình lưu trữ vào sp bằng json.loads. Đọc dữ liệu/cấu hình lưu trữ vào old bằng json.loads. Xác minh điều kiện sha256_file(ROOT / 'data/processed/atrdf_dataset4_s0.csv') == sp['source_sha256']; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    sp=json.loads((ROOT/'results/real/s0_dataset4/split_indices.json').read_text());old=json.loads((ROOT/'results/raw_pilot/pilot_indices.json').read_text());assert sha256_file(ROOT/'data/processed/atrdf_dataset4_s0.csv')==sp['source_sha256']
    # VI: Lấy phần dữ liệu sp['split_indices'] đưa vào splits. Tính sample từ lambda pool, n: np.sort(rng.choice(np.array(pool), min(n, len(pool)), replace=False)).
    splits=sp['split_indices'];sample=lambda pool,n:np.sort(rng.choice(np.array(pool),min(n,len(pool)),replace=False))
    ref=np.array(old['train_normal']);fit=sample(sorted(set(splits['train'])-set(ref)),10000);val=sample(sorted(set(splits['validation'])-set(old['validation'])),5000);test=sample(sorted(set(splits['test'])-set(old['test'])),10000)
    # VI: Khởi tạo cấu trúc dữ liệu ids chứa các trường hoặc phần tử dùng bên dưới. Xác minh điều kiện sum(map(len, ids.values())) == len(set(np.concatenate(list(ids.values())))); nếu sai, dừng kiểm thử hoặc thí nghiệm. Xác minh điều kiện not set(test) & set(old['test']); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    ids={'reference':ref,'fit':fit,'validation':val,'test':test};assert sum(map(len,ids.values()))==len(set(np.concatenate(list(ids.values()))));assert not set(test)&set(old['test'])
    # VI: Khởi tạo cấu trúc dữ liệu rawhash chứa các trường hoặc phần tử dùng bên dưới. Khởi tạo cấu trúc dữ liệu counts chứa các trường hoặc phần tử dùng bên dưới.
    rawhash={};counts={}
    # VI: Nạp và đối chiếu dữ liệu cần dùng cho thí nghiệm.
    def load(family,frame,wanted):
        # VI: Tính file từ a.json_dir / f'dataset_{family}_train.json'. Tính dấu kiểm tra nội dung cho rawhash[str(family)] bằng sha256_file. Khởi tạo cấu trúc dữ liệu out chứa các trường hoặc phần tử dùng bên dưới. Đặt giá trị ban đầu/cấu hình count = 0.
        file=a.json_dir/f'dataset_{family}_train.json';rawhash[str(family)]=sha256_file(file);out={};count=0
        for i,obj in enumerate(stream_array(file)):
            # VI: Cập nhật count bằng giá trị 1 theo phép Add.
            count+=1
            if i not in wanted:continue
            # VI: Lấy phần dữ liệu obj['request'] đưa vào r. Xác minh điều kiện ('attack' if 'Attack_Tag' in r else 'normal') == frame.label.iloc[i]; nếu sai, dừng kiểm thử hoặc thí nghiệm. Xác minh điều kiện safe_text(r.get('Attack_Tag')) == frame.attack_type.iloc[i]; nếu sai, dừng kiểm thử hoặc thí nghiệm. Xác minh điều kiện all((v == frame[k].iloc[i] for k, v in derive(obj).items())); nếu sai, dừng kiểm thử hoặc thí nghiệm.
            r=obj['request'];assert ('attack' if 'Attack_Tag' in r else 'normal')==frame.label.iloc[i];assert safe_text(r.get('Attack_Tag'))==frame.attack_type.iloc[i];assert all(v==frame[k].iloc[i] for k,v in derive(obj).items()),i
            out[i]=clean(r)
        assert count==len(frame) and len(out)==len(wanted);counts[str(family)]=count;return out
    rows=load(4,d,set(np.concatenate(list(ids.values()))));print('family4 aligned',len(rows),flush=True)
    seen=set();removed={};data={};labels={};types={};frames={}
    for k,ix in ids.items():
        keep=[i for i in ix if fingerprint(rows[i]) not in seen];seen.update(fingerprint(rows[i]) for i in keep);ids[k]=np.array(keep,dtype=int);removed[k]=len(ix)-len(keep);data[k]=[rows[i] for i in keep];frames[k]=d.iloc[keep];labels[k]=(frames[k].label=='attack').to_numpy();types[k]=frames[k].attack_type.to_numpy()
    print('content disjoint sizes',{k:len(v) for k,v in data.items()},'removed',removed,flush=True)
    d4keys=set(map(tuple,d[list(FEATURES)].itertuples(index=False,name=None)));cross={}
    for family in (1,2,3):
        frame=all_d[all_d.source_dataset==f'dataset_{family}'].reset_index(drop=True);pool=[i for i,x in enumerate(frame[list(FEATURES)].itertuples(index=False,name=None)) if x not in d4keys];ix=sample(pool,2000);raw=load(family,frame,set(ix));keep=[i for i in ix if fingerprint(raw[i]) not in seen];k=f'family{family}';data[k]=[raw[i] for i in keep];frames[k]=frame.iloc[keep];labels[k]=(frames[k].label=='attack').to_numpy();types[k]=frames[k].attack_type.to_numpy();cross[k]={'eligible':len(pool),'sampled':len(ix),'removed_content_overlap':len(ix)-len(keep),'indices':[int(i) for i in keep]};print(k,len(keep),flush=True)
    assert not labels['reference'].any();m=MRGPrototype();loss=m.fit(data['reference']);soft=SoftStructure().fit(data['reference']);retr=Retrieval(data['reference']);retr_rec=Retrieval(data['reference'],True);print('base models trained',flush=True)
    # VI: Khởi tạo cấu trúc dữ liệu X chứa các trường hoặc phần tử dùng bên dưới. Khởi tạo cấu trúc dữ liệu hard chứa các trường hoặc phần tử dùng bên dưới. Khởi tạo cấu trúc dữ liệu ae chứa các trường hoặc phần tử dùng bên dưới. Khởi tạo cấu trúc dữ liệu ft chứa các trường hoặc phần tử dùng bên dưới.
    X={};hard={};ae={};ft={};fr={};char={};char_rec={};scores={};fit_y=labels['fit']
    # VI: Xây dựng mô hình văn bản đối chứng theo cấu hình thử nghiệm.
    def textmodel():return make_pipeline(TfidfVectorizer(analyzer='char',ngram_range=(2,4),min_df=3,max_features=30000,sublinear_tf=True,dtype=np.float32),LogisticRegression(max_iter=500,C=2,random_state=42))
    text=textmodel();text_r=textmodel();text.fit([payload(r) for r in data['fit']],fit_y);text_r.fit([payload(r,True) for r in data['fit']],fit_y)
    for k in ('fit','validation','test','family1','family2','family3'):
        # VI: Lấy phần dữ liệu data[k] đưa vào rr. Khởi tạo cấu trúc dữ liệu errs chứa các trường hoặc phần tử dùng bên dưới.
        rr=data[k];errs=[]
        with torch.no_grad():
            for j in range(0,len(rr),256):
                x=m.vector(rr[j:j+256]);errs.extend(((m.ae(x)-x)**2).mean(1).numpy())
        # VI: Tạo hoặc biến đổi dữ liệu số ae[k] bằng np.array. Tạo hoặc biến đổi dữ liệu số hard[k] bằng np.array. Tạo hoặc biến đổi dữ liệu số ft[k] bằng np.array. Tạo hoặc biến đổi dữ liệu số fr[k] bằng np.array.
        ae[k]=np.array(errs);hard[k]=np.array([not m.tree.check(r)[0] for r in rr]);ft[k]=np.array([retr.score(r) for r in rr]);fr[k]=np.array([retr_rec.score(r) for r in rr]);char[k]=text.decision_function([payload(r) for r in rr]);char_rec[k]=text_r.decision_function([payload(r,True) for r in rr]);X[k]=np.column_stack([np.array([soft.score(r) for r in rr]),np.log1p(100*ae[k]),ft[k],fr[k]]);print('scored',k,flush=True)
    # VI: Khởi tạo cấu trúc dữ liệu configs chứa các trường hoặc phần tử dùng bên dưới.
    configs={'Soft MRG + FT calibration':list(range(7)),'Soft MRG only':list(range(6)),'Soft MRG + FT recursive':[0,1,2,3,4,5,7]}
    for name,cols in configs.items():
        model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=500,C=1,random_state=42));model.fit(X['fit'][:,cols],fit_y);scores[name]={k:model.decision_function(x[:,cols]) for k,x in X.items()}
    # VI: Tính scores['Character payload baseline'] từ char. Tính scores['Character payload recursive'] từ char_rec.
    scores['Character payload baseline']=char;scores['Character payload recursive']=char_rec
    vi=rng.permutation(len(labels['validation']));stack=vi[:len(vi)//2];cal=vi[len(vi)//2:];stackx={k:np.column_stack([scores['Soft MRG + FT calibration'][k],char[k]]) for k in X};model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=500,C=1,random_state=42));model.fit(stackx['validation'][stack],labels['validation'][stack]);scores['Hybrid stacked + character']={k:model.decision_function(x) for k,x in stackx.items()}
    neg=~labels['validation'][cal];ath=float(np.quantile(ae['validation'][cal][neg],.95));fth=float(np.quantile(ft['validation'][cal][neg],.95));hard_or={k:hard[k]|(ae[k]>ath)|(ft[k]>fth) for k in X}
    # VI: Khởi tạo cấu trúc dữ liệu out chứa các trường hoặc phần tử dùng bên dưới.
    out={'scope':'Retrospective internal holdout and cross-family ATRDF stress test; not external ground truth or paper replication. Missing Attack_Tag presumed normal. No challenge validation. No test tuning.','seed':2601,'hashes':rawhash,'raw_counts':counts,'sizes':{k:{'n':len(v),'attack':int(labels[k].sum())} for k,v in data.items()},'content_overlap_removed':removed,'cross_family':{k:{x:y for x,y in v.items() if x!='indices'} for k,v in cross.items()},'threshold_rule':'strict >; minimal normal-score quantile meeting <=1% FPR on calibration (not guaranteed on test).','stack_n':len(stack),'cal_n':len(cal),'loss':[loss[0],loss[-1]],'models':{},'environment':{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'sklearn':sklearn.__version__,'gensim':gensim_version(),'scipy':scipy.__version__}}
    # VI: Đánh giá đầu vào theo cấu hình hiện tại và tổng hợp kết quả.
    def evaluate(p,k,s=None):
        z=metric(labels[k],p,types[k]);z['pr_auc']=float(average_precision_score(labels[k],s)) if s is not None else None;return z
    for name,ss in scores.items():
        th=choose_threshold(labels['validation'][cal],ss['validation'][cal]);out['models'][name]={'threshold':th,'cal_fpr':float(np.mean(ss['validation'][cal][neg]>th)),**{k:evaluate(ss[k]>th,k,ss[k]) for k in ('test','family1','family2','family3')}}
    # VI: Khởi tạo cấu trúc dữ liệu out['models']['Hard OR reference'] chứa các trường hoặc phần tử dùng bên dưới.
    out['models']['Hard OR reference']={'thresholds':[ath,fth],'cal_fpr':float(np.mean(hard_or['validation'][cal][neg])),**{k:evaluate(hard_or[k],k) for k in ('test','family1','family2','family3')}}
    for name,folder in [('S0','s0_seed42'),('S1','s1')]:
        b=ROOT/'results/current'/folder;model=joblib.load(b/'model.joblib');meta=json.loads((b/'metrics.json').read_text());th=meta.get('validation_selected_threshold',meta.get('threshold'));rr={}
        for k in ('test','family1','family2','family3'):
            s=model.predict_proba(frames[k][list(FEATURES)])[:,1];rr[k]=evaluate(s>=th,k,s)
        # VI: Khởi tạo cấu trúc dữ liệu out['models'][name] chứa các trường hoặc phần tử dùng bên dưới.
        out['models'][name]={'threshold':th,**rr}
    # VI: Tính out['elapsed_s'] từ time.perf_counter() - t0.
    out['elapsed_s']=time.perf_counter()-t0
    (a.out/'metrics.json').write_text(json.dumps(out,indent=2),encoding='utf8');(a.out/'indices.json').write_text(json.dumps({**{k:v.tolist() for k,v in ids.items()},'stack_validation_positions':stack.tolist(),'calibration_validation_positions':cal.tolist(),**{k:v['indices'] for k,v in cross.items()}},indent=2));print(json.dumps({k:{kk:{'f1':z['f1'],'fpr':z['fpr'],'log4j':z['by_attack'].get('LOG4J')} for kk,z in v.items() if kk in ('test','family1','family2','family3')} for k,v in out['models'].items()},indent=2),flush=True)
if __name__=='__main__':main()
