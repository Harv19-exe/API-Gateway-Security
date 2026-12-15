# VI: Thử nghiệm truy hồi phân cấp endpoint và hiệu chỉnh tail khi thiếu mẫu, không phải FT-ANN gốc.
"""R18/R19: prefix routing and pooled calibration; retrospective ATRDF only."""
import argparse, collections, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from research.optional_dependencies import FastText
from sklearn.metrics import average_precision_score
from research.refine_hybrid import ROOT, payload, fingerprint, ep, lex, clean, metric, derive, stream_array, sha256_file, safe_text, choose_threshold
from research.endpoint_fewshot import CosineIndex, group_indices

# VI: Tạo các khóa truy hồi từ endpoint đầy đủ tới tiền tố, method và global.
def route_keys(key):
    # VI: Tính (method, path) từ key.
    method,path=key
    return [("full",method,path),("prefix2",method,path[:2]),("prefix1",method,path[:1]),("method",method,()),("global","",())]

# VI: Chỉ mục nhóm endpoint theo cấp phân cấp và số lượng mẫu.
class RoutingIndex:
    # VI: Khởi tạo tham số, trạng thái và thành phần nội bộ của đối tượng.
    def __init__(self,keys,seed=42):
        groups=collections.defaultdict(list)
        for i,key in enumerate(keys):
            for g in route_keys(key):groups[g].append(i)
        rng=np.random.default_rng(seed);self.groups={k:rng.permutation(v) for k,v in groups.items()}
    # VI: Chọn nhóm truy hồi đáp ứng số mẫu hỗ trợ tối thiểu.
    def route(self,key,mode='hierarchy',min_support=20):
        c=route_keys(key)
        if mode=='global':return c[-1]
        if mode=='full':return c[0] if c[0] in self.groups else c[-1]
        if mode!='hierarchy':raise ValueError('invalid mode')
        return next((g for g in c[:-1] if len(self.groups.get(g,[]))>=min_support),c[-1])
    # VI: Tính điểm cho request/nhóm request theo mô hình đã học; không huấn luyện lại bằng request đang đánh giá.
    def score(self,ref,q,keys,mode,min_support=20):
        routes=[self.route(k,mode,min_support) for k in keys];scores=np.empty(len(q))
        for g,ix in group_indices(routes).items():
            ids=self.groups[g] if g[0]=='global' else self.groups[g][:100];idx=CosineIndex(ref[ids])
            for start in range(0,len(ix),128):
                batch=ix[start:start+128];scores[batch]=idx.query(q[batch],3)[1].mean(axis=1)
        return scores,routes

# VI: Ước lượng xác suất đuôi thực nghiệm trên điểm normal đã sắp xếp; có làm trơn.
def tail(sorted_normal,s):
    # VI: Tạo hoặc biến đổi dữ liệu số a bằng np.asarray.
    a=np.asarray(sorted_normal,float)
    if not len(a):raise ValueError('empty calibration')
    return (1+len(a)-np.searchsorted(a,s,side='left'))/(len(a)+1)

# VI: Hiệu chỉnh điểm bằng phân phối đuôi normal theo cấp và shrinkage.
class TailCalibrator:
    """Smoothed group tail, pooled by routing level; not a coverage guarantee."""
    # VI: Khởi tạo tham số, trạng thái và thành phần nội bộ của đối tượng.
    def __init__(self,s,routes,normal,tau=200):
        if tau<=0:raise ValueError('tau must be positive')
        # VI: Tính self.tau từ tau. Tạo hoặc biến đổi dữ liệu số self.all bằng np.sort. Khởi tạo cấu trúc dữ liệu self.level chứa các trường hoặc phần tử dùng bên dưới. Khởi tạo cấu trúc dữ liệu self.group chứa các trường hoặc phần tử dùng bên dưới.
        self.tau=tau;self.all=np.sort(np.asarray(s)[normal]);self.level={};self.group={}
        if not len(self.all):raise ValueError('no normal calibration')
        for key,ix in group_indices([g[0] for g in routes]).items():
            # VI: Lấy phần dữ liệu np.asarray(s)[ix][normal[ix]] đưa vào vals.
            vals=np.asarray(s)[ix][normal[ix]]
            if len(vals):self.level[key]=np.sort(vals)
        for key,ix in group_indices(routes).items():
            # VI: Lấy phần dữ liệu np.asarray(s)[ix][normal[ix]] đưa vào vals.
            vals=np.asarray(s)[ix][normal[ix]]
            if len(vals):self.group[key]=np.sort(vals)
    # VI: Chuyển điểm sang thang hiệu chỉnh, kết hợp phân phối nhóm với phân phối gộp khi được bật.
    def transform(self,s,routes,group=True):
        # VI: Tạo hoặc biến đổi dữ liệu số out bằng np.empty.
        out=np.empty(len(s))
        for g,ix in group_indices(routes).items():
            a=np.asarray(s)[ix];pooled=tail(self.level.get(g[0],self.all),a);local=self.group.get(g)
            if group and local is not None:
                # VI: Tính w từ len(local) / (len(local) + self.tau). Tính pooled từ w * tail(local, a) + (1 - w) * pooled.
                w=len(local)/(len(local)+self.tau);pooled=w*tail(local,a)+(1-w)*pooled
            # VI: Tính out[ix] từ 1 - pooled.
            out[ix]=1-pooled
        return out

# VI: Điểm vào thực thi: đọc cấu hình, chạy quy trình của module và lưu kết quả/bằng chứng.
def main():
    p=argparse.ArgumentParser();p.add_argument('--json-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);assert not (a.out/'metrics.json').exists();t=time.perf_counter();rng=np.random.default_rng(2605)
    # VI: Đọc dữ liệu/cấu hình lưu trữ vào d bằng pd.read_csv. Đọc dữ liệu/cấu hình lưu trữ vào sp bằng json.loads. Xác minh điều kiện sha256_file(ROOT / 'data/processed/atrdf_dataset4_s0.csv') == sp['source_sha256']; nếu sai, dừng kiểm thử hoặc thí nghiệm. Lấy phần dữ liệu sp['split_indices'] đưa vào spl.
    d=pd.read_csv(ROOT/'data/processed/atrdf_dataset4_s0.csv',keep_default_na=False);sp=json.loads((ROOT/'results/real/s0_dataset4/split_indices.json').read_text());assert sha256_file(ROOT/'data/processed/atrdf_dataset4_s0.csv')==sp['source_sha256'];spl=sp['split_indices']
    prior=[json.loads((ROOT/'results'/x).read_text()) for x in ['raw_pilot/pilot_indices.json','refinement/indices.json','adaptive/indices.json','ft_study/indices.json','endpoint_study/indices.json']]
    # VI: Lấy các chỉ số chưa được sử dụng trong những vòng trước.
    def remaining(k):return sorted(set(spl[k])-set().union(*(set(z[k]) for z in prior)))
    v=rng.choice(remaining('validation'),8000,replace=False);ids={'reference':prior[-1]['reference'],'calibration':sorted(v[:4000]),'selection':sorted(v[4000:]),'test':remaining('test')};wanted=set().union(*(set(x) for x in ids.values()));assert len(wanted)==sum(map(len,ids.values()))
    # VI: Tính raw từ a.json_dir / 'dataset_4_train.json'. Tính dấu kiểm tra nội dung cho h bằng sha256_file. Xác minh điều kiện h == json.loads((ROOT / 'results/endpoint_study/metrics.json').read_text())['raw_sha256']; nếu sai, dừng kiểm thử hoặc thí nghiệm. Khởi tạo cấu trúc dữ liệu rows chứa các trường hoặc phần tử dùng bên dưới.
    raw=a.json_dir/'dataset_4_train.json';h=sha256_file(raw);assert h==json.loads((ROOT/'results/endpoint_study/metrics.json').read_text())['raw_sha256'];rows={};count=0
    for i,obj in enumerate(stream_array(raw)):
        # VI: Cập nhật count bằng giá trị 1 theo phép Add.
        count+=1
        if i in wanted:
            # VI: Lấy phần dữ liệu obj['request'] đưa vào r. Xác minh điều kiện ('attack' if 'Attack_Tag' in r else 'normal') == d.label.iloc[i]; nếu sai, dừng kiểm thử hoặc thí nghiệm. Xác minh điều kiện safe_text(r.get('Attack_Tag')) == d.attack_type.iloc[i]; nếu sai, dừng kiểm thử hoặc thí nghiệm. Xác minh điều kiện all((v == d[k].iloc[i] for k, v in derive(obj).items())); nếu sai, dừng kiểm thử hoặc thí nghiệm.
            r=obj['request'];assert ('attack' if 'Attack_Tag' in r else 'normal')==d.label.iloc[i];assert safe_text(r.get('Attack_Tag'))==d.attack_type.iloc[i];assert all(v==d[k].iloc[i] for k,v in derive(obj).items()),i;rows[i]=clean(r)
    assert count==len(d) and len(rows)==len(wanted);print('matched',len(rows),flush=True)
    seen=set();data={};labels={};types={};keys={};removed={}
    for k,ix in ids.items():
        # VI: Khởi tạo cấu trúc dữ liệu keep chứa các trường hoặc phần tử dùng bên dưới.
        keep=[]
        for i in ix:
            f=fingerprint(rows[i])
            if f not in seen:keep.append(int(i));seen.add(f)
        removed[k]=len(ix)-len(keep);ids[k]=keep;data[k]=[rows[i] for i in keep];labels[k]=(d.label.iloc[keep]=='attack').to_numpy();types[k]=d.attack_type.iloc[keep].to_numpy();keys[k]=[ep(r) for r in data[k]]
    assert not labels['reference'].any();print('dedup',{k:len(v) for k,v in ids.items()},flush=True)
    routing=RoutingIndex(keys['reference']);tokens={k:[lex(payload(r,True)) or ['empty'] for r in v] for k,v in data.items()};model=FastText(sentences=tokens['reference'],vector_size=100,window=5,epochs=5,sg=0,min_count=2,workers=1,seed=42,bucket=20000,alpha=.05)
    vec={k:np.asarray([np.mean([model.wv[t] for t in ts],axis=0) for ts in v],np.float32) for k,v in tokens.items()};print('trained',flush=True)
    # VI: Khởi tạo cấu trúc dữ liệu out chứa các trường hoặc phần tử dùng bên dưới.
    out={'scope':'Retrospective dataset4, exact cosine, same normal corpus and FT100, support cap 100 per local group and full global pool; not exact FT-ANN. Excludes retained historical val/test row IDs, not all prior content/campaigns. No external holdout.','raw_sha256':h,'seed':2605,'matched':len(rows),'removed':removed,'sizes':{k:{'n':len(v),'attack':int(labels[k].sum())} for k,v in data.items()},'groups':dict(collections.Counter(k[0] for k in routing.groups)),'routing':{},'models':{}}
    out['full_groups_under20']=sum(len(v)<20 for k,v in routing.groups.items() if k[0]=='full');out['full_groups_under5']=sum(len(v)<5 for k,v in routing.groups.items() if k[0]=='full')
    # VI: Khởi tạo cấu trúc dữ liệu scores chứa các trường hoặc phần tử dùng bên dưới. Khởi tạo cấu trúc dữ liệu evalkeys chứa các trường hoặc phần tử dùng bên dưới.
    scores={};evalkeys=('calibration','selection','test')
    for mode in ('global','full','hierarchy'):
        # VI: Khởi tạo cấu trúc dữ liệu rawscore chứa các trường hoặc phần tử dùng bên dưới. Khởi tạo cấu trúc dữ liệu routes chứa các trường hoặc phần tử dùng bên dưới.
        rawscore={};routes={}
        for k in evalkeys:
            rawscore[k],routes[k]=routing.score(vec['reference'],vec[k],keys[k],mode);print('scored',mode,k,flush=True)
        out['routing'][mode]={k:dict(collections.Counter(g[0] for g in routes[k])) for k in evalkeys};scores[mode+' raw']=rawscore
        if mode!='global':
            cal=TailCalibrator(rawscore['calibration'],routes['calibration'],~labels['calibration']);out['routing'][mode]['calibrated_groups']=len(cal.group)
            for group in (False,True):scores[mode+(' shrink' if group else ' level')]={k:cal.transform(rawscore[k],routes[k],group) for k in evalkeys}
    for name,s in scores.items():
        th=choose_threshold(labels['selection'],s['selection'],.005);out['models'][name]={'threshold':th,'selection':metric(labels['selection'],s['selection']>th,types['selection'])}
    out['selected']=max(out['models'],key=lambda n:(out['models'][n]['selection']['recall'],-out['models'][n]['selection']['fpr']))
    for name,s in scores.items():
        th=out['models'][name]['threshold'];z=metric(labels['test'],s['test']>th,types['test']);z['pr_auc']=float(average_precision_score(labels['test'],s['test']));out['models'][name]['test']=z
    out['elapsed_s']=time.perf_counter()-t;(a.out/'indices.json').write_text(json.dumps(ids));(a.out/'metrics.json').write_text(json.dumps(out,indent=2));print('done',out['elapsed_s'],flush=True)
if __name__=='__main__':main()
