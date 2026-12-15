from research.optional_dependencies import gensim_version
# VI: Hợp nhất thích ứng: giới hạn ảnh hưởng của Hybrid theo số mẫu normal đã học tại endpoint; chọn trọng số trên validation.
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
    t0=time.perf_counter();torch.set_num_threads(1);torch.use_deterministic_algorithms(True);rng=np.random.default_rng(2602)
    # VI: Đọc dữ liệu/cấu hình lưu trữ vào d bằng pd.read_csv. Đọc dữ liệu/cấu hình lưu trữ vào all_d bằng pd.read_csv.
    d=pd.read_csv(ROOT/'data/processed/atrdf_dataset4_s0.csv',keep_default_na=False);all_d=pd.read_csv(ROOT/'data/processed/atrdf_s0_train_only.csv',keep_default_na=False)
    # VI: Đọc dữ liệu/cấu hình lưu trữ vào sp bằng json.loads. Đọc dữ liệu/cấu hình lưu trữ vào old bằng json.loads. Xác minh điều kiện sha256_file(ROOT / 'data/processed/atrdf_dataset4_s0.csv') == sp['source_sha256']; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    sp=json.loads((ROOT/'results/real/s0_dataset4/split_indices.json').read_text());old=json.loads((ROOT/'results/raw_pilot/pilot_indices.json').read_text());assert sha256_file(ROOT/'data/processed/atrdf_dataset4_s0.csv')==sp['source_sha256']
    # VI: Lấy phần dữ liệu sp['split_indices'] đưa vào splits. Tính sample từ lambda pool, n: np.sort(rng.choice(np.array(pool), min(n, len(pool)), replace=False)).
    splits=sp['split_indices'];sample=lambda pool,n:np.sort(rng.choice(np.array(pool),min(n,len(pool)),replace=False))
    # VI: Đọc dữ liệu/cấu hình lưu trữ vào prev bằng json.loads. Đọc dữ liệu/cấu hình lưu trữ vào prior bằng json.loads. Tạo hoặc biến đổi dữ liệu số ref bằng np.array. Tạo hoặc biến đổi dữ liệu số fit bằng np.array.
    prev=json.loads((ROOT/'results/refinement/indices.json').read_text()); prior=json.loads((ROOT/'results/refinement/metrics.json').read_text()); ref=np.array(prev['reference']);fit=np.array(prev['fit']);val=sample(sorted(set(splits['validation'])-set(old['validation'])-set(prev['validation'])),5400);test=sample(sorted(set(splits['test'])-set(old['test'])-set(prev['test'])),8000)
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
        frame=all_d[all_d.source_dataset==f'dataset_{family}'].reset_index(drop=True);excluded=set(prev[f'family{family}']);pool=[i for i,x in enumerate(frame[list(FEATURES)].itertuples(index=False,name=None)) if x not in d4keys and i not in excluded];ix=sample(pool,1000);raw=load(family,frame,set(ix));keep=[i for i in ix if fingerprint(raw[i]) not in seen];k=f'family{family}';data[k]=[raw[i] for i in keep];frames[k]=frame.iloc[keep];labels[k]=(frames[k].label=='attack').to_numpy();types[k]=frames[k].attack_type.to_numpy();cross[k]={'eligible':len(pool),'sampled':len(ix),'removed_content_overlap':len(ix)-len(keep),'indices':[int(i) for i in keep]};print(k,len(keep),flush=True)
    assert not labels['reference'].any();m=MRGPrototype();loss=m.fit(data['reference']);soft=SoftStructure().fit(data['reference']);retr=Retrieval(data['reference']);print('base models trained',flush=True)
    # VI: Khởi tạo cấu trúc dữ liệu X chứa các trường hoặc phần tử dùng bên dưới. Khởi tạo cấu trúc dữ liệu hard chứa các trường hoặc phần tử dùng bên dưới. Khởi tạo cấu trúc dữ liệu ae chứa các trường hoặc phần tử dùng bên dưới. Khởi tạo cấu trúc dữ liệu ft chứa các trường hoặc phần tử dùng bên dưới.
    X={};hard={};ae={};ft={};fr={};char={};char_rec={};scores={};fit_y=labels['fit']
    # VI: Xây dựng mô hình văn bản đối chứng theo cấu hình thử nghiệm.
    def textmodel():return make_pipeline(TfidfVectorizer(analyzer='char',ngram_range=(2,4),min_df=3,max_features=30000,sublinear_tf=True,dtype=np.float32),LogisticRegression(max_iter=500,C=2,random_state=42))
    text=textmodel();text.fit([payload(r) for r in data['fit']],fit_y)
    for k in ('fit','validation','test','family1','family2','family3'):
        # VI: Lấy phần dữ liệu data[k] đưa vào rr. Khởi tạo cấu trúc dữ liệu errs chứa các trường hoặc phần tử dùng bên dưới.
        rr=data[k];errs=[]
        with torch.no_grad():
            for j in range(0,len(rr),256):
                x=m.vector(rr[j:j+256]);errs.extend(((m.ae(x)-x)**2).mean(1).numpy())
        ae[k]=np.array(errs);hard[k]=np.array([not m.tree.check(r)[0] for r in rr]);ft[k]=np.array([retr.score(r) for r in rr]);char[k]=text.decision_function([payload(r) for r in rr]);X[k]=np.column_stack([np.array([soft.score(r) for r in rr]),np.log1p(100*ae[k]),ft[k]]);print('scored',k,flush=True)
    # VI: Khởi tạo cấu trúc dữ liệu configs chứa các trường hoặc phần tử dùng bên dưới.
    configs={'Soft MRG + FT calibration':list(range(7)),'Soft MRG only':list(range(6)),}
    for name,cols in configs.items():
        model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=500,C=1,random_state=42));model.fit(X['fit'][:,cols],fit_y);scores[name]={k:model.decision_function(x[:,cols]) for k,x in X.items()}
    # VI: Tính scores['Character payload baseline'] từ char.
    scores['Character payload baseline']=char
    vi=rng.permutation(len(labels['validation']));stack,tune,cal=np.array_split(vi,3)
    support={k:np.array([soft.endpoints[ep(r)] for r in data[k]]) for k in X}
    # VI: Ghép các đặc trưng/điểm thành ma trận cho mô hình hợp nhất.
    def stack_scores(name):
        stackx={k:np.column_stack([scores[name][k],char[k]]) for k in X}
        model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=500,C=1,random_state=42));model.fit(stackx['validation'][stack],labels['validation'][stack]);return {k:model.decision_function(x) for k,x in stackx.items()}
    full=stack_scores('Soft MRG + FT calibration');noft=stack_scores('Soft MRG only');scores['Ungated stack + FT']=full;scores['Ungated stack without FT']=noft
    w,tuning=choose_weight(labels['validation'][tune],types['validation'][tune],char['validation'][tune],full['validation'][tune],support['validation'][tune])
    scores['Adaptive fixed']={k:adaptive_score(char[k],full[k],support[k],1) for k in X}
    scores['Adaptive selected']={k:adaptive_score(char[k],full[k],support[k],w) for k in X}
    scores['Adaptive no FT']={k:adaptive_score(char[k],noft[k],support[k],w) for k in X}
    print('selected weight',w,flush=True)
    neg=~labels['validation'][cal];ath=float(np.quantile(ae['validation'][cal][neg],.95));fth=float(np.quantile(ft['validation'][cal][neg],.95));hard_or={k:hard[k]|(ae[k]>ath)|(ft[k]>fth) for k in X}
    # VI: Khởi tạo cấu trúc dữ liệu out chứa các trường hoặc phần tử dùng bên dưới.
    out={'scope':'New row samples excluding prior RAW and refinement test/validation. Retrospective original group split, not untouched external data or exact paper replication. No challenge validation. Content fingerprint exclusion across current partitions, within-partition repeats retained.','seed':2602,'selected_weight':w,'tuning':tuning,'tune_n':len(tune),'endpoint_support':{k:{'unseen_fraction':float(np.mean(v==0)),'median':float(np.median(v))} for k,v in support.items()},'hashes':rawhash,'raw_counts':counts,'sizes':{k:{'n':len(v),'attack':int(labels[k].sum())} for k,v in data.items()},'content_overlap_removed':removed,'cross_family':{k:{x:y for x,y in v.items() if x!='indices'} for k,v in cross.items()},'threshold_rule':'strict >; minimal normal-score quantile meeting <=0.5% FPR on calibration (not guaranteed on test).','stack_n':len(stack),'cal_n':len(cal),'loss':[loss[0],loss[-1]],'models':{},'environment':{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'sklearn':sklearn.__version__,'gensim':gensim_version(),'scipy':scipy.__version__}}
    # VI: Đánh giá đầu vào theo cấu hình hiện tại và tổng hợp kết quả.
    def evaluate(p,k,s=None):
        z=metric(labels[k],p,types[k]);z['pr_auc']=float(average_precision_score(labels[k],s)) if s is not None else None;return z
    # VI: Khởi tạo cấu trúc dữ liệu predictions chứa các trường hoặc phần tử dùng bên dưới.
    predictions={}
    for name,ss in scores.items():
        th=choose_threshold(labels['validation'][cal],ss['validation'][cal],.005);out['models'][name]={'threshold':th,'cal_fpr':float(np.mean(ss['validation'][cal][neg]>th)),**{k:evaluate(ss[k]>th,k,ss[k]) for k in ('test','family1','family2','family3')}}
        predictions[name]={k:ss[k]>th for k in ('test','family1','family2','family3')}
    out['paired_ci_vs_character']={name:{k:paired_ci(labels[k],predictions['Character payload baseline'][k],predictions[name][k],types[k]) for k in predictions[name]} for name in ('Adaptive selected','Adaptive fixed','Ungated stack + FT')}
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
    (a.out/'metrics.json').write_text(json.dumps(out,indent=2),encoding='utf8');(a.out/'indices.json').write_text(json.dumps({**{k:v.tolist() for k,v in ids.items()},'stack_validation_positions':stack.tolist(),'calibration_validation_positions':cal.tolist(),'tune_validation_positions':tune.tolist(),**{k:v['indices'] for k,v in cross.items()}},indent=2));print(json.dumps({k:{kk:{'f1':z['f1'],'fpr':z['fpr'],'log4j':z['by_attack'].get('LOG4J')} for kk,z in v.items() if kk in ('test','family1','family2','family3')} for k,v in out['models'].items()},indent=2),flush=True)
if __name__=='__main__':main()
