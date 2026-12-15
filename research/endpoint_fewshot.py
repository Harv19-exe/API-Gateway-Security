# VI: Đối chứng FastText/TF-IDF cosine, tìm kiếm global hoặc theo endpoint và ngưỡng few-shot.
"""R12–R15: local 100d FastText and endpoint few-shot cosine retrieval.
Exact search is the oracle; HNSW is optional, not silently substituted.
"""
import argparse, collections, json, time, hashlib, platform
from pathlib import Path
import numpy as np
import pandas as pd
from research.optional_dependencies import FastText
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score
from research.refine_hybrid import ROOT, payload, fingerprint, choose_threshold, ep, lex, clean, metric, FEATURES, derive, stream_array, sha256_file, safe_text

# VI: Chỉ mục cosine exact hoặc HNSW tùy backend; hỗ trợ truy vấn k láng giềng.
class CosineIndex:
    # VI: Khởi tạo tham số, trạng thái và thành phần nội bộ của đối tượng.
    def __init__(self, x, backend='exact'):
        # VI: Chuyển vector tham chiếu sang float32 để giảm RAM và đồng nhất phép tính.
        self.x=np.asarray(x,dtype=np.float32)
        if self.x.ndim!=2 or not len(self.x) or not np.isfinite(self.x).all(): raise ValueError('invalid vectors')
        # VI: Chuẩn hóa L2 từng vector để tích vô hướng trở thành cosine similarity; epsilon tránh chia 0.
        self.x=self.x/np.maximum(np.linalg.norm(self.x,axis=1,keepdims=True),1e-12)
        # VI: Tính self.backend từ backend.
        self.backend=backend
        # VI: Chỉ dùng HNSW khi backend được chỉ định rõ; thư viện thiếu sẽ báo lỗi, không giả lập kết quả HNSW.
        if backend=='hnsw':
            import hnswlib
            # VI: Khởi tạo đồ thị HNSW cosine, đặt seed, M, ef_construction, thêm vector và đặt ef tìm kiếm.
            self.index=hnswlib.Index(space='cosine',dim=self.x.shape[1]);self.index.init_index(max_elements=len(self.x),ef_construction=100,M=16,random_seed=42);self.index.add_items(self.x,np.arange(len(self.x)),num_threads=1);self.index.set_ef(100)
        elif backend!='exact':raise ValueError('unknown backend')
    # VI: Truy vấn các láng giềng theo vector/nhóm và trả khoảng cách hoặc điểm tương ứng.
    def query(self,q,k=3):
        # VI: Chuẩn hóa vector truy vấn giống reference; giới hạn k không vượt số mẫu.
        q=np.asarray(q,np.float32);q=q/np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1e-12);k=min(k,len(self.x))
        if self.backend=='hnsw':
            # VI: Truy vấn HNSW nếu có thư viện, giới hạn khoảng cách cosine trong [0,2].
            ids,d=self.index.knn_query(q,k=k,num_threads=1);return ids,np.clip(d,0,2)
        # VI: Tìm chính xác bằng 1 - cosine similarity; sắp xếp ổn định và trả k láng giềng gần nhất.
        ds=np.clip(1-q@self.x.T,0,2);ids=np.argsort(ds,axis=1,kind='stable')[:,:k];return ids,np.take_along_axis(ds,ids,axis=1)

def group_indices(keys):
    g=collections.defaultdict(list)
    for i,k in enumerate(keys):g[k].append(i)
    return g

# VI: Tạo các mức số mẫu tham chiếu lồng nhau để so sánh few-shot.
def nested_support(groups,seed=42):
    # VI: Tạo bộ sinh ngẫu nhiên rng để lấy mẫu có thể tái lập.
    rng=np.random.default_rng(seed)
    return {k:rng.permutation(v) for k,v in sorted(groups.items())}

# VI: Tính điểm truy hồi theo endpoint và dùng fallback khi thiếu mẫu.
def endpoint_scores(ref,q,ref_keys,q_keys,order,budget,backend='exact',local=True):
    # For unknown endpoints, use the global union of selected support examples.
    selected={k:v[:budget] for k,v in order.items()};union=np.concatenate(list(selected.values()))
    global_index=CosineIndex(ref[union],backend);out=np.empty(len(q));known=np.zeros(len(q),bool)
    for k,ix in group_indices(q_keys).items():
        # VI: Tính known[ix] từ k in selected.
        known[ix]=k in selected
        # VI: Tính idx từ CosineIndex(ref[selected[k]], backend) if local and k in selected else global_index.
        idx=CosineIndex(ref[selected[k]],backend) if local and k in selected else global_index
        out[ix]=idx.query(q[ix],k=3)[1].mean(axis=1)
    return out,known,len(union)

# VI: Hiệu chỉnh ngưỡng global và ngưỡng nhóm nếu đủ normal calibration.
def calibrated_thresholds(y,s,keys,budget=.005,min_norm=200):
    fallback=choose_threshold(y,s,budget);thresholds={}
    for k,ix in group_indices(keys).items():
        # VI: Lấy phần dữ liệu np.asarray(s)[ix][~np.asarray(y)[ix]] đưa vào neg.
        neg=np.asarray(s)[ix][~np.asarray(y)[ix]]
        if len(neg)>=min_norm:
            neg=np.sort(neg);thresholds[k]=float(neg[max(0,len(neg)-int(np.floor(budget*len(neg)))-1)])
    return fallback,thresholds

# VI: Chuyển điểm mô hình thành dự đoán bằng ngưỡng tương ứng.
def predict(s,keys,fallback,thresholds):return np.asarray(s)>np.array([thresholds.get(k,fallback) for k in keys])

# VI: Điểm vào thực thi: đọc cấu hình, chạy quy trình của module và lưu kết quả/bằng chứng.
def main():
    # VI: Tạo bộ đọc tham số dòng lệnh p. Khai báo tùy chọn dòng lệnh cho người chạy thí nghiệm.
    p=argparse.ArgumentParser();p.add_argument('--json-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--backend',choices=['exact','hnsw'],default='exact');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);assert not (a.out/'metrics.json').exists()
    # VI: Ghi mốc đồng hồ t0 để đo thời gian. Tạo bộ sinh ngẫu nhiên rng để lấy mẫu có thể tái lập. Đọc dữ liệu/cấu hình lưu trữ vào d bằng pd.read_csv. Đọc dữ liệu/cấu hình lưu trữ vào sp bằng json.loads.
    t0=time.perf_counter();rng=np.random.default_rng(2604);d=pd.read_csv(ROOT/'data/processed/atrdf_dataset4_s0.csv',keep_default_na=False);sp=json.loads((ROOT/'results/real/s0_dataset4/split_indices.json').read_text());assert sha256_file(ROOT/'data/processed/atrdf_dataset4_s0.csv')==sp['source_sha256'];spl=sp['split_indices']
    prior=[json.loads((ROOT/'results'/x).read_text()) for x in ['raw_pilot/pilot_indices.json','refinement/indices.json','adaptive/indices.json','ft_study/indices.json']];old=json.loads((ROOT/'results/ft_study/metrics.json').read_text());sample=lambda pool,n:np.sort(rng.choice(sorted(pool),min(n,len(pool)),replace=False));ids={'reference':np.array(prior[-1]['reference']),'validation':sample(set(spl['validation'])-set().union(*(set(z['validation']) for z in prior)),4000),'test':sample(set(spl['test'])-set().union(*(set(z['test']) for z in prior)),6000)}
    assert sum(map(len,ids.values()))==len(set(np.concatenate(list(ids.values()))));wanted=set(np.concatenate(list(ids.values())));raw=a.json_dir/'dataset_4_train.json';h=sha256_file(raw);assert h==old['hashes']['4'];rows={};count=0
    for i,obj in enumerate(stream_array(raw)):
        # VI: Cập nhật count bằng giá trị 1 theo phép Add.
        count+=1
        if i in wanted:
            # VI: Lấy phần dữ liệu obj['request'] đưa vào r. Xác minh điều kiện ('attack' if 'Attack_Tag' in r else 'normal') == d.label.iloc[i]; nếu sai, dừng kiểm thử hoặc thí nghiệm. Xác minh điều kiện safe_text(r.get('Attack_Tag')) == d.attack_type.iloc[i]; nếu sai, dừng kiểm thử hoặc thí nghiệm. Xác minh điều kiện all((v == d[k].iloc[i] for k, v in derive(obj).items())); nếu sai, dừng kiểm thử hoặc thí nghiệm.
            r=obj['request'];assert ('attack' if 'Attack_Tag' in r else 'normal')==d.label.iloc[i];assert safe_text(r.get('Attack_Tag'))==d.attack_type.iloc[i];assert all(v==d[k].iloc[i] for k,v in derive(obj).items()),i;rows[i]=clean(r)
    assert count==len(d) and len(rows)==len(wanted);print('aligned',len(rows),flush=True)
    seen=set();data={};labels={};types={};keys={};removed={}
    for name,ix in ids.items():
        # VI: Khởi tạo cấu trúc dữ liệu keep chứa các trường hoặc phần tử dùng bên dưới.
        keep=[]
        for i in ix:
            f=fingerprint(rows[i]);
            if f not in seen:keep.append(int(i));seen.add(f)
        removed[name]=len(ix)-len(keep);ids[name]=keep;data[name]=[rows[i] for i in keep];labels[name]=(d.label.iloc[keep]=='attack').to_numpy();types[name]=d.attack_type.iloc[keep].to_numpy();keys[name]=[ep(r) for r in data[name]]
    assert not labels['reference'].any();print('unique', {k:len(v) for k,v in data.items()},flush=True)
    order=nested_support(group_indices(keys['reference']));tokens={k:[lex(payload(r,True)) or ['empty'] for r in v] for k,v in data.items()};out={'scope':'Retrospective dataset4 only; new validation/test row IDs relative to prior retained IDs; exact content dedup in current partitions; no external data. Normal embedding pretraining uses all reference rows, few-shot refers only to retrieval index, not end-to-end training. Endpoint is existing typed path key. Not exact FT-ANN replication.','seed':2604,'backend':a.backend,'raw_sha256':h,'sizes':{k:{'n':len(v),'attack':int(labels[k].sum())} for k,v in data.items()},'removed':removed,'endpoints':len(order),'models':{},'environment':{'python':platform.python_version(),'numpy':np.__version__}}
    # Equal normal-only training corpus, compare dimension and exact cosine; no labeled training.
    for dim in (32,100):
        model=FastText(sentences=tokens['reference'],vector_size=dim,window=5,epochs=5,sg=0,min_count=2,workers=1,seed=42,bucket=20000,alpha=.05)
        vec={k:np.asarray([np.mean([model.wv[t] for t in ts],axis=0) for ts in v],np.float32) for k,v in tokens.items()};print('embedding',dim,flush=True)
        for budget in (5,20,100):
            for local in (False,True):
                # VI: Tính name từ f'FT{dim}-{budget}-' + ('endpoint' if local else 'global'). Khởi tạo cấu trúc dữ liệu ss chứa các trường hoặc phần tử dùng bên dưới. Khởi tạo cấu trúc dữ liệu coverage chứa các trường hoặc phần tử dùng bên dưới. Ghi mốc đồng hồ start để đo thời gian.
                name=f'FT{dim}-{budget}-'+('endpoint' if local else 'global');ss={};coverage={};start=time.perf_counter()
                for k in ('validation','test'):
                    ss[k],known,n=endpoint_scores(vec['reference'],vec[k],keys['reference'],keys[k],order,budget,a.backend,local);coverage[k]=int(known.sum())
                fallback,thresholds=calibrated_thresholds(labels['validation'],ss['validation'],keys['validation']);modes={'global_threshold':{},'endpoint_threshold':thresholds} if local else {'global_threshold':{}}
                for mode,th in modes.items():
                    pred=predict(ss['test'],keys['test'],fallback,th);z=metric(labels['test'],pred,types['test']);z['pr_auc']=float(average_precision_score(labels['test'],ss['test']));vp=predict(ss['validation'],keys['validation'],fallback,th);out['models'][name+'-'+mode]={'test':z,'validation':metric(labels['validation'],vp,types['validation']),'support_n':n,'known':coverage,'local_threshold_count':len(th),'test_local_calibrated':sum(k in th for k in keys['test']),'fallback_threshold':fallback,'elapsed_s':time.perf_counter()-start}
            print('budget',dim,budget,flush=True)
    # Normal-only sparse character cosine oracle under same endpoint support budget.
    vectorizer=TfidfVectorizer(analyzer='char',ngram_range=(2,4),min_df=2,max_features=30000,sublinear_tf=True,dtype=np.float32);v={};v['reference']=vectorizer.fit_transform([payload(r,True) for r in data['reference']]);
    for k in ('validation','test'):v[k]=vectorizer.transform([payload(r,True) for r in data[k]])
    for budget in (5,20,100):
        selected={k:x[:budget] for k,x in order.items()};union=np.concatenate(list(selected.values()));ss={}
        for k in ('validation','test'):
            # VI: Tạo hoặc biến đổi dữ liệu số s bằng np.empty.
            s=np.empty(len(data[k]));
            for endpoint,ix in group_indices(keys[k]).items():
                ixr=selected.get(endpoint,union);sim=(v[k][ix]@v['reference'][ixr].T).toarray();n=min(3,len(ixr));s[ix]=1-np.sort(sim,axis=1)[:,-n:].mean(axis=1)
            # VI: Tính ss[k] từ s.
            ss[k]=s
        fallback,th=calibrated_thresholds(labels['validation'],ss['validation'],keys['validation']);z=metric(labels['test'],predict(ss['test'],keys['test'],fallback,th),types['test']);z['pr_auc']=float(average_precision_score(labels['test'],ss['test']));out['models'][f'CharCosine-{budget}-endpoint_threshold']={'test':z,'validation':metric(labels['validation'],predict(ss['validation'],keys['validation'],fallback,th),types['validation']),'support_n':len(union),'local_threshold_count':len(th)};print('char budget',budget,flush=True)
    out['elapsed_s']=time.perf_counter()-t0;(a.out/'metrics.json').write_text(json.dumps(out,indent=2));(a.out/'indices.json').write_text(json.dumps(ids));print('done',out['elapsed_s'],flush=True)
if __name__=='__main__':main()
