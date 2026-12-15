# VI: So sánh FastText mean, IDF, biểu diễn theo trường và hiệu chỉnh; đối chứng TF-IDF có nhãn.
"""R05: support-gated fusion; experimental, not exact paper replication."""
from research.refine_hybrid import *

# VI: Tính độ tin cậy của nhóm theo số mẫu hỗ trợ; không có mẫu thì ảnh hưởng bằng 0.
def support_gate(count,scale=50.):
    # VI: Tạo hoặc biến đổi dữ liệu số c bằng np.asarray.
    c=np.asarray(count,float)
    if scale<=0 or not np.isfinite(c).all() or (c<0).any():raise ValueError('invalid support')
    return c/(c+scale)

# VI: Hợp nhất điểm anchor và điểm Hybrid bằng trọng số phụ thuộc độ hỗ trợ.
def adaptive_score(anchor,alternate,count,weight=1.,cap=1.,scale=50.):
    if not 0<=weight<=1 or cap<0:raise ValueError('invalid fusion')
    # VI: Tạo hoặc biến đổi dữ liệu số (a, b, c) bằng np.broadcast_arrays.
    a,b,c=np.broadcast_arrays(np.asarray(anchor,float),np.asarray(alternate,float),np.asarray(count,float))
    if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('invalid score')
    return a+weight*support_gate(c,scale)*np.clip(b-a,-cap,cap)

# VI: Chọn trọng số bằng validation theo tiêu chí đã định, không dùng test.
def choose_weight(y,types,anchor,alternate,count):
    # VI: Khởi tạo cấu trúc dữ liệu results chứa các trường hoặc phần tử dùng bên dưới.
    results={}
    for w in (0.,.25,.5,1.):
        s=adaptive_score(anchor,alternate,count,w);th=choose_threshold(y,s,.005);results[w]=metric(y,s>th,types)
    # VI: Lấy phần dữ liệu results[0.0] đưa vào baseline. Tính target từ lambda z: z['by_attack'].get('LOG4J', {}).get('recall', 0.0).
    baseline=results[0.];target=lambda z:z['by_attack'].get('LOG4J',{}).get('recall',0.)
    ok=[w for w,z in results.items() if w>0 and z['f1']>=baseline['f1']-.005 and target(z)>target(baseline)]
    return (max(ok,key=lambda w:(target(results[w]),results[w]['f1'],-w)) if ok else 0.),results

# VI: Tính khoảng tin cậy cho chênh lệch dự đoán ghép cặp bằng bootstrap.
def paired_ci(y,a,b,types):
    # VI: Tạo bộ sinh ngẫu nhiên rng để lấy mẫu có thể tái lập. Khởi tạo cấu trúc dữ liệu out chứa các trường hoặc phần tử dùng bên dưới.
    rng=np.random.default_rng(711);out={}
    for name,mask in [('fpr',~y),('log4j_recall',types=='LOG4J')]:
        # VI: Tính diff từ b[mask].astype(float) - a[mask].astype(float).
        diff=b[mask].astype(float)-a[mask].astype(float)
        if not len(diff):continue
        bs=[rng.choice(diff,len(diff),replace=True).mean() for _ in range(1000)]
        # VI: Khởi tạo cấu trúc dữ liệu out[name] chứa các trường hoặc phần tử dùng bên dưới.
        out[name]={'delta':float(diff.mean()),'ci95':np.quantile(bs,[.025,.975]).tolist(),'n':len(diff)}
    return out

# VI: Điểm vào thực thi: đọc cấu hình, chạy quy trình của module và lưu kết quả/bằng chứng.
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--json-dir',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True); assert not (a.out/'metrics.json').exists(), 'refuse overwrite'
    t0=time.perf_counter();torch.set_num_threads(1);torch.use_deterministic_algorithms(True);rng=np.random.default_rng(2603)
    # VI: Đọc dữ liệu/cấu hình lưu trữ vào d bằng pd.read_csv. Đọc dữ liệu/cấu hình lưu trữ vào all_d bằng pd.read_csv.
    d=pd.read_csv(ROOT/'data/processed/atrdf_dataset4_s0.csv',keep_default_na=False);all_d=pd.read_csv(ROOT/'data/processed/atrdf_s0_train_only.csv',keep_default_na=False)
    # VI: Đọc dữ liệu/cấu hình lưu trữ vào sp bằng json.loads. Đọc dữ liệu/cấu hình lưu trữ vào old bằng json.loads. Xác minh điều kiện sha256_file(ROOT / 'data/processed/atrdf_dataset4_s0.csv') == sp['source_sha256']; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    sp=json.loads((ROOT/'results/real/s0_dataset4/split_indices.json').read_text());old=json.loads((ROOT/'results/raw_pilot/pilot_indices.json').read_text());assert sha256_file(ROOT/'data/processed/atrdf_dataset4_s0.csv')==sp['source_sha256']
    # VI: Lấy phần dữ liệu sp['split_indices'] đưa vào splits. Tính sample từ lambda pool, n: np.sort(rng.choice(np.array(pool), min(n, len(pool)), replace=False)).
    splits=sp['split_indices'];sample=lambda pool,n:np.sort(rng.choice(np.array(pool),min(n,len(pool)),replace=False))
    # VI: Đọc dữ liệu/cấu hình lưu trữ vào prev bằng json.loads. Đọc dữ liệu/cấu hình lưu trữ vào recent bằng json.loads. Đọc dữ liệu/cấu hình lưu trữ vào prior bằng json.loads. Tạo hoặc biến đổi dữ liệu số ref bằng np.array.
    prev=json.loads((ROOT/'results/refinement/indices.json').read_text());recent=json.loads((ROOT/'results/adaptive/indices.json').read_text()); prior=json.loads((ROOT/'results/refinement/metrics.json').read_text()); ref=np.array(prev['reference']);fit=np.array(prev['fit']);val=sample(sorted(set(splits['validation'])-set(old['validation'])-set(prev['validation'])-set(recent['validation'])),4000);test=sample(sorted(set(splits['test'])-set(old['test'])-set(prev['test'])-set(recent['test'])),6000)
    # VI: Khởi tạo cấu trúc dữ liệu ids chứa các trường hoặc phần tử dùng bên dưới. Xác minh điều kiện sum(map(len, ids.values())) == len(set(np.concatenate(list(ids.values())))); nếu sai, dừng kiểm thử hoặc thí nghiệm. Xác minh điều kiện not set(test) & set(old['test']); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    ids={'reference':ref,'fit':fit,'validation':val,'test':test};assert sum(map(len,ids.values()))==len(set(np.concatenate(list(ids.values()))));assert not set(test)&set(old['test'])
    # VI: Khởi tạo cấu trúc dữ liệu rawhash chứa các trường hoặc phần tử dùng bên dưới. Khởi tạo cấu trúc dữ liệu counts chứa các trường hoặc phần tử dùng bên dưới.
    rawhash={};counts={}
    # VI: Nạp và đối chiếu dữ liệu cần dùng cho thí nghiệm.
    def load(family,frame,wanted):
        # VI: Tính file từ a.json_dir / f'dataset_{family}_train.json'. Tính dấu kiểm tra nội dung cho rawhash[str(family)] bằng sha256_file. Xác minh điều kiện rawhash[str(family)] == prior['hashes'][str(family)]; nếu sai, dừng kiểm thử hoặc thí nghiệm. Khởi tạo cấu trúc dữ liệu out chứa các trường hoặc phần tử dùng bên dưới.
        file=a.json_dir/f'dataset_{family}_train.json';rawhash[str(family)]=sha256_file(file);assert rawhash[str(family)]==prior['hashes'][str(family)];out={};count=0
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
        frame=all_d[all_d.source_dataset==f'dataset_{family}'].reset_index(drop=True);excluded=set(prev[f'family{family}'])|set(recent[f'family{family}']);pool=[i for i,x in enumerate(frame[list(FEATURES)].itertuples(index=False,name=None)) if x not in d4keys and i not in excluded];ix=sample(pool,600);raw=load(family,frame,set(ix));keep=[i for i in ix if fingerprint(raw[i]) not in seen];k=f'family{family}';data[k]=[raw[i] for i in keep];frames[k]=frame.iloc[keep];labels[k]=(frames[k].label=='attack').to_numpy();types[k]=frames[k].attack_type.to_numpy();cross[k]={'eligible':len(pool),'sampled':len(ix),'removed_content_overlap':len(ix)-len(keep),'indices':[int(i) for i in keep]};print(k,len(keep),flush=True)
    # VI: Xác minh điều kiện not labels['reference'].any(); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert not labels['reference'].any()
    # VI: Khởi tạo cấu trúc dữ liệu keys chứa các trường hoặc phần tử dùng bên dưới.
    keys=('fit','validation','test','family1','family2','family3')
    # VI: Biến nội dung request thành token cho bước vector hóa; áp dụng quy tắc của module hiện tại.
    def tokens(r):return lex(payload(r)) or ['empty']
    # VI: Tách token riêng theo trường của request.
    def field_tokens(r):
        from urllib.parse import parse_qsl
        u=urlsplit(r['url']);p=[u.path]+[v for _,v in parse_qsl(u.query,keep_blank_values=True)]+[r['body']]+[v for k,v in sorted(r['headers'].items()) if k in CONTENT_HEADERS]
        return [lex(normalize_text(v,True)) or ['empty'] for v in p[:24] if v] or [['empty']]
    ref=data['reference'];sent=[tokens(r) for r in ref];fs=[t for r in ref for t in field_tokens(r)]
    # VI: Huấn luyện mô hình theo cấu hình và dữ liệu truyền vào.
    def train(sents,sg):
        ft=FastText(sentences=sents,vector_size=32,window=5,epochs=5,sg=sg,min_count=2,workers=1,seed=42,bucket=20000)
        df=collections.Counter(t for s in sents for t in set(s));w={t:1+np.log((len(sents)+1)/(n+1)) for t,n in df.items()};default=1+np.log(len(sents)+1)
        # VI: Vector hóa token theo embedding đã học.
        def vec(t,weighted=False):
            x=np.average([ft.wv[v] for v in t],axis=0,weights=[w.get(v,default) for v in t] if weighted else None);return x/max(float(np.linalg.norm(x)),1e-12)
        return vec
    v=train(sent,0);vf=train(fs,1);tree=cKDTree([v(t) for t in sent]);wtree=cKDTree([v(t,True) for t in sent]);ftree=cKDTree([vf(t,True) for t in fs]);print('FT trained',len(fs),flush=True)
    # VI: Truy vấn các láng giềng theo vector/nhóm và trả khoảng cách hoặc điểm tương ứng.
    def query(tree,x,eps=.2):return tree.query(x,k=3,eps=eps)[0].mean(axis=-1)
    text=make_pipeline(TfidfVectorizer(analyzer='char',ngram_range=(2,4),min_df=3,max_features=30000,sublinear_tf=True,dtype=np.float32),LogisticRegression(max_iter=500,C=2,random_state=42));text.fit([payload(r) for r in data['fit']],labels['fit'])
    X={};scores={n:{} for n in ('FT mean','FT IDF','FT field max','TF-IDF')};bench={}
    for k in keys:
        rr=data[k];tok=[tokens(r) for r in rr];q=np.array([v(t) for t in tok]);g=query(tree,q);w=query(wtree,[v(t,True) for t in tok]);f=[]
        for r in rr:
            z=query(ftree,[vf(t,True) for t in field_tokens(r)]);f.append([z.max(),z.mean()])
        # VI: Tạo hoặc biến đổi dữ liệu số f bằng np.asarray. Tạo hoặc biến đổi dữ liệu số X[k] bằng np.column_stack. Tính scores['FT mean'][k] từ g. Tính scores['FT IDF'][k] từ w.
        f=np.asarray(f);X[k]=np.column_stack([g,w,f]);scores['FT mean'][k]=g;scores['FT IDF'][k]=w;scores['FT field max'][k]=f[:,0];scores['TF-IDF'][k]=text.decision_function([payload(r) for r in rr]);print('scored',k,flush=True)
        if k=='test':
            q=q[:500];t=time.perf_counter();exact=query(tree,q,0);ex=time.perf_counter()-t;t=time.perf_counter();approx=query(tree,q);apx=time.perf_counter()-t;bench={'n':len(q),'exact_ms':ex*1000,'approx_ms':apx*1000,'max_distance_delta':float(np.max(abs(exact-approx)))}
    model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=500,random_state=42));model.fit(X['fit'],labels['fit']);scores['FT calibrated']={k:model.decision_function(X[k]) for k in keys}
    stack,cal=np.array_split(rng.permutation(len(labels['validation'])),2);xx={k:np.column_stack([X[k],scores['TF-IDF'][k]]) for k in keys};model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=500,random_state=42));model.fit(xx['validation'][stack],labels['validation'][stack]);scores['TF-IDF + FT']={k:model.decision_function(xx[k]) for k in keys}
    # VI: Khởi tạo cấu trúc dữ liệu out chứa các trường hoặc phần tử dùng bên dưới.
    out={'scope':'Independent FT retrieval variants, not exact FT-ANN. Retrospective ATRDF split, fresh row indices, exact content exclusion across current partitions only. FT normal reference extra training; same labeled fit for TF-IDF and FT calibration, fusion uses extra validation half. No external data.','seed':2603,'sizes':{k:{'n':len(v),'attack':int(labels[k].sum())} for k,v in data.items()},'removed':removed,'hashes':rawhash,'cal_n':len(cal),'stack_n':len(stack),'ann_benchmark':bench,'models':{}}
    # VI: Khởi tạo cấu trúc dữ liệu pred chứa các trường hoặc phần tử dùng bên dưới.
    pred={}
    for name,ss in scores.items():
        th=choose_threshold(labels['validation'][cal],ss['validation'][cal],.005);out['models'][name]={'threshold':th};pred[name]={}
        for k in ('test','family1','family2','family3'):
            p=ss[k]>th;pred[name][k]=p;z=metric(labels[k],p,types[k]);z['pr_auc']=float(average_precision_score(labels[k],ss[k]));out['models'][name][k]=z
    out['paired_ci_vs_tfidf']={k:paired_ci(labels['test'],pred['TF-IDF']['test'],pred[k]['test'],types['test']) for k in ('FT calibrated','TF-IDF + FT')};out['elapsed_s']=time.perf_counter()-t0
    (a.out/'metrics.json').write_text(json.dumps(out,indent=2));(a.out/'indices.json').write_text(json.dumps({**{k:v.tolist() for k,v in ids.items()},**{k:v['indices'] for k,v in cross.items()},'stack_positions':stack.tolist(),'cal_positions':cal.tolist()}));print(json.dumps(out,indent=2),flush=True)
if __name__=='__main__':main()
