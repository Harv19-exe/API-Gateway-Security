# VI: Prototype kết hợp MRG và FastText retrieval trên dữ liệu mô phỏng; kiểm tra recursive parsing.
"""Synthetic engineering experiment: MRG + local FastText + approximate KD-tree.
Not paper FT-ANN reproduction; no Tranco corpus, HNSW or author tokenizer.
"""
from pathlib import Path
import re,json,time,random
from urllib.parse import urlsplit,parse_qsl
import numpy as np
from scipy.spatial import cKDTree
from research.optional_dependencies import FastText
from sklearn.metrics import confusion_matrix,precision_recall_fscore_support
import torch
from research.mrg_prototype import MRGPrototype
# VI: Lấy phần dữ liệu Path(__file__).resolve().parents[1] đưa vào ROOT.
ROOT=Path(__file__).resolve().parents[1]

# VI: Duyệt dữ liệu lồng nhau theo giới hạn để tạo biểu diễn văn bản.
def flatten(v,depth=0):
    if depth>8:return ['depth_limit']
    if isinstance(v,dict):return [t for k,x in sorted(v.items()) for t in ['key_'+str(k),*flatten(x,depth+1)]]
    if isinstance(v,list):return [t for x in v for t in flatten(x,depth+1)]
    if isinstance(v,str):
        # VI: Thử thực hiện khối có thể phát sinh lỗi; các nhánh except/finally xử lý hoặc dọn dẹp theo quy định.
        try:
            # VI: Đọc dữ liệu/cấu hình lưu trữ vào obj bằng json.loads.
            obj=json.loads(v)
            if isinstance(obj,(dict,list)):return flatten(obj,depth+1)
        except (ValueError,RecursionError):pass
    return re.findall(r'[a-zA-Z]+|\d+|[^\w\s]',str(v).lower())[:256]

# VI: Biến nội dung request thành token cho bước vector hóa; áp dụng quy tắc của module hiện tại.
def tokens(r,recursive):
    body=r.get('body',''); text=flatten(body) if recursive else re.findall(r'[a-zA-Z]+|\d+|[^\w\s]',str(body).lower())[:256]
    return [r['method'].lower(), *re.findall('[a-z]+',urlsplit(r['url']).path.lower()), *[k for k,v in parse_qsl(urlsplit(r['url']).query)], *text][:512] or ['empty']

# VI: Tạo khóa endpoint từ method và path chuẩn hóa.
def ep(r):return (r['method'],re.sub(r'/\d+(?=/|$)','/{id}',urlsplit(r['url']).path))
# VI: Nhánh FastText và chỉ mục truy hồi, đo khoảng cách tới các mẫu tham chiếu.
class Retrieval:
    # VI: Khởi tạo tham số, trạng thái và thành phần nội bộ của đối tượng.
    def __init__(self,recursive):self.recursive=recursive
    # VI: Chuyển dữ liệu sang vector số để đưa vào mô hình hoặc chỉ mục.
    def vector(self,r):
        v=np.mean([self.ft.wv[t] for t in tokens(r,self.recursive)],axis=0);return v/max(np.linalg.norm(v),1e-12)
    # VI: Học/thống kê từ dữ liệu tham chiếu đã truyền vào, lưu trạng thái cần cho suy luận.
    def fit(self,train,val):
        self.ft=FastText(sentences=[tokens(x,self.recursive) for x in train],vector_size=100,window=5,epochs=5,sg=0,min_count=1,workers=1,seed=42,bucket=10000)
        # VI: Khởi tạo cấu trúc dữ liệu self.index chứa các trường hoặc phần tử dùng bên dưới. Khởi tạo cấu trúc dữ liệu self.threshold chứa các trường hoặc phần tử dùng bên dưới.
        self.index={};self.threshold={}
        for k in sorted(set(map(ep,train))):
            x=np.array([self.vector(r) for r in train if ep(r)==k]);self.index[k]=cKDTree(x)
            scores=[self.score(r) for r in val if ep(r)==k];self.threshold[k]=float(np.quantile(scores,.95)) if scores else 2.
    # VI: Tính điểm cho request/nhóm request theo mô hình đã học; không huấn luyện lại bằng request đang đánh giá.
    def score(self,r,eps=.2):
        tree=self.index.get(ep(r));return 2. if tree is None else float(tree.query(self.vector(r),k=min(3,tree.n),eps=eps)[0].mean())
    # VI: Kiểm tra cấu trúc trước, sau đó so lỗi tái tạo hoặc điểm truy hồi với ngưỡng đã học.
    def detect(self,r):return ep(r) not in self.index or self.score(r)>self.threshold[ep(r)]

# VI: Tạo các nhóm mẫu mô phỏng phục vụ đối chứng.
def fixtures():
    # VI: Khởi tạo cấu trúc dữ liệu colors chứa các trường hoặc phần tử dùng bên dưới. Khởi tạo cấu trúc dữ liệu names chứa các trường hoặc phần tử dùng bên dưới. Tạo bộ sinh ngẫu nhiên rng để lấy mẫu có thể tái lập.
    colors=['amber','blue','green','silver']; names=['notebook','pencil','folder','paper']; rng=random.Random(42)
    # VI: Tạo hoặc xử lý dữ liệu trung gian cho quy trình/ca kiểm thử này.
    def normal(i):
        resource=['orders','catalog'][i%2]; item=names[rng.randrange(4)]; color=colors[rng.randrange(4)]; count=rng.randrange(1,9)
        # VI: Khởi tạo cấu trúc dữ liệu body chứa các trường hoặc phần tử dùng bên dưới.
        body={'item':item,'detail':{'color':color,'count':count},'note':'standard delivery'}
        return {'method':'POST','url':f'/{resource}/{i}?page={i%3}','headers':{'accept':'application/json'},'body':json.dumps(body,sort_keys=True)}
    tr=[normal(i) for i in range(384)];va=[normal(i) for i in range(1000,1128)];te=[]
    for i in range(2000,2128):te.append(('normal',normal(i),0))
    for i in range(3000,3064):
        r=normal(i);r['url']=r['url'].replace('/orders/','/unknown/').replace('/catalog/','/unknown/');te.append(('structure',r,1))
    for i in range(4000,4064):
        r=normal(i);b=json.loads(r['body']);b['note']='unrelated astronomy telescope nebula';r['body']=json.dumps(b,sort_keys=True);te.append(('novel_content',r,1))
    for i in range(5000,5064):
        r=normal(i);b=json.loads(r['body']);b['detail']=json.dumps({'unexpected':'astronomy nebula telescope','count':4});r['body']=json.dumps(b,sort_keys=True);te.append(('nested_novel',r,1))
    return tr,va,te

# VI: Điểm vào thực thi: đọc cấu hình, chạy quy trình của module và lưu kết quả/bằng chứng.
def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);tr,va,te=fixtures();m=MRGPrototype();m.fit(tr);a=Retrieval(False);a.fit(tr,va);b=Retrieval(True);b.fit(tr,va)
    # VI: Khởi tạo cấu trúc dữ liệu result chứa các trường hoặc phần tử dùng bên dưới.
    result={'scope':'synthetic engineering ablation; labels artificial, not attack efficacy','train':len(tr),'validation':len(va),'test':len(te),'thresholds':{'flat':{str(k):v for k,v in a.threshold.items()},'recursive':{str(k):v for k,v in b.threshold.items()}},'models':{},'ann_approximation':{'backend':'scipy cKDTree eps=.2; Euclidean on unit vectors, not HNSW','max_abs_score_error':max(abs(b.score(r)-b.score(r,0)) for _,r,_ in te)}}
    y=[z for _,_,z in te]
    for name,fun in [('MRG prototype',lambda r:m.detect(r)['action']=='BLOCK'),('FT retrieval',a.detect),('MRG + FT',lambda r:m.detect(r)['action']=='BLOCK' or a.detect(r)),('MRG + FT + recursive',lambda r:m.detect(r)['action']=='BLOCK' or b.detect(r))]:
        # VI: Khởi tạo cấu trúc dữ liệu p chứa các trường hoặc phần tử dùng bên dưới. Khởi tạo cấu trúc dữ liệu times chứa các trường hoặc phần tử dùng bên dưới.
        p=[];times=[]
        for _,r,_ in te:
            # VI: Ghi mốc đồng hồ start để đo thời gian. Bổ sung dữ liệu vào cấu trúc bằng p.append. Bổ sung dữ liệu vào cấu trúc bằng times.append.
            start=time.perf_counter();p.append(bool(fun(r)));times.append((time.perf_counter()-start)*1000)
        tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel();prec,rec,f1,_=precision_recall_fscore_support(y,p,average='binary',zero_division=0)
        # VI: Khởi tạo cấu trúc dữ liệu result['models'][name] chứa các trường hoặc phần tử dùng bên dưới.
        result['models'][name]={'precision':float(prec),'recall':float(rec),'f1':float(f1),'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),'p95_ms':float(np.quantile(times,.95)),'by_fixture':{k:{'n':sum(t==k for t,_,_ in te),'block_rate':float(np.mean([v for v,(t,_,_) in zip(p,te) if t==k]))} for k in sorted(set(t for t,_,_ in te))}}
    (ROOT/'results/round3/hybrid.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
