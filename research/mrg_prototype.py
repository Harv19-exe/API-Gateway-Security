# VI: Prototype MRG: cây đường dẫn có kiểu và Autoencoder 256 chiều, học trên normal request.
"""MRG-inspired engineering prototype, not a paper reproduction.
Paper: Levi & Dubin, arXiv:2604.19471v1, sections IV–V.
Synthetic fixtures only by default. No claims of ATRDF metrics.
"""
from collections import defaultdict
from dataclasses import dataclass,field
from urllib.parse import urlsplit,parse_qsl
import re,json,time
from pathlib import Path
import numpy as np
from sklearn.feature_extraction import FeatureHasher
import torch
from torch import nn

# VI: Lấy phần dữ liệu Path(__file__).resolve().parents[1] đưa vào ROOT.
ROOT=Path(__file__).resolve().parents[1]
UUID=re.compile(r'[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}\Z')

# VI: Phân kiểu giá trị thành integer, UUID hoặc string.
def kind(value):
    if value.isascii() and value.isdigit(): return 'integer'
    if UUID.fullmatch(value): return 'uuid'
    return 'string'

# VI: Chuẩn hóa đoạn đường dẫn động theo kiểu, giữ nguyên literal tĩnh.
def path_key(s):
    t=kind(s)
    return ('dynamic',t) if t!='string' else ('static',s)

# VI: Tách URL thành các đoạn path, HTTP method và cặp query key/value.
def parse(req):
    u=urlsplit(req['url']); return [s for s in u.path.split('/') if s],req['method'].upper(),parse_qsl(u.query,keep_blank_values=True)

# VI: Node của trie, chứa nhánh con và thông tin method/query.
@dataclass
class Node:
    children:dict=field(default_factory=dict)
    methods:dict=field(default_factory=lambda:defaultdict(lambda:defaultdict(set)))

# VI: Cây đường dẫn phân kiểu tham số động, lưu method và kiểu query đã học.
class ReducedTree:
    """Path trie with typed segments; online reduction at insertion (own simplification)."""
    # VI: Khởi tạo tham số, trạng thái và thành phần nội bộ của đối tượng.
    def __init__(self): self.root=Node()
    # VI: Học/thống kê từ dữ liệu tham chiếu đã truyền vào, lưu trạng thái cần cho suy luận.
    def fit(self,requests):
        for req in requests:
            parts,method,query=parse(req); node=self.root
            for seg in parts: node=node.children.setdefault(path_key(seg),Node())
            # VI: Lấy phần dữ liệu node.methods[method] đưa vào params.
            params=node.methods[method]
            for k,v in query: params[k].add(kind(v))
        return self
    # VI: Đối chiếu đầu vào với cấu trúc hoặc điều kiện đã học; trả kết quả và lý do.
    def check(self,req):
        parts,method,query=parse(req);node=self.root
        for seg in parts:
            # Exact literal takes precedence; generalization only numeric/UUID.
            k=path_key(seg)
            if k not in node.children:return False,'unknown_path_segment'
            # VI: Lấy phần dữ liệu node.children[k] đưa vào node.
            node=node.children[k]
        if method not in node.methods:return False,'unknown_method'
        for k,v in query:
            if k not in node.methods[method]:return False,'unknown_query_key'
            if kind(v) not in node.methods[method][k]:return False,'query_type_mismatch'
        return True,'schema_match'
    # VI: Duyệt cây để xuất cấu trúc API đã học.
    def schema(self):
        # VI: Khởi tạo cấu trúc dữ liệu entries chứa các trường hoặc phần tử dùng bên dưới.
        entries=[]
        # VI: Duyệt đệ quy cây để thu thập kết quả hoặc đếm node.
        def walk(node,parts):
            for method,params in sorted(node.methods.items()):entries.append({'path':'/'+ '/'.join(parts),'method':method,'query_types':{k:sorted(v) for k,v in sorted(params.items())}})
            for (kind,value),child in sorted(node.children.items()):walk(child,parts+[value if kind=='static' else '{'+value+'}'])
        walk(self.root,[]);return entries

# VI: Mạng neural nén và tái tạo vector; lỗi tái tạo lớn là tín hiệu bất thường.
class Autoencoder(nn.Module):
    # VI: Khởi tạo tham số, trạng thái và thành phần nội bộ của đối tượng.
    def __init__(self):
        # VI: Khai báo kích thước mạng 256 → 128 → 64 → 16 → 64 → 128 → 256.
        super().__init__(); layers=[]; sizes=[256,128,64,16,64,128,256]
        # VI: Tạo từng cặp lớp liên tiếp trong kiến trúc.
        for a,b in zip(sizes[:-1],sizes[1:]):
            # VI: Cập nhật layers bằng giá trị [nn.Linear(a, b)] theo phép Add.
            layers += [nn.Linear(a,b)]
            # VI: Chỉ thêm chuẩn hóa và ReLU cho lớp trung gian; lớp đầu ra tuyến tính.
            if b!=256:layers += [nn.BatchNorm1d(b),nn.ReLU()]
        # VI: Ghép các lớp Linear/BatchNorm/ReLU thành mạng encoder-decoder.
        self.net=nn.Sequential(*layers)
    # VI: Chạy vector đầu vào qua mạng Autoencoder để tái tạo vector.
    def forward(self,x):return self.net(x)

# VI: Prototype MRG với cây typed trie và Autoencoder, chưa tái hiện đầy đủ paper.
class MRGPrototype:
    # VI: Khởi tạo tham số, trạng thái và thành phần nội bộ của đối tượng.
    def __init__(self):
        torch.manual_seed(42);self.tree=ReducedTree();self.hasher=FeatureHasher(n_features=256,input_type='string');self.ae=Autoencoder();self.threshold=None
    # VI: Biến nội dung request thành token cho bước vector hóa; áp dụng quy tắc của module hiện tại.
    @staticmethod
    def tokens(req):
        # Explicit engineering choice: field-level tokens, not a confirmed author tokenizer.
        _,_,q=parse(req)
        return ['H:'+str(k).lower()+'='+str(v) for k,v in sorted(req.get('headers',{}).items()) if str(k).lower() not in {'attack_tag','x-attack-tag'}]+['QP:'+k+'='+v for k,v in q]+['B:'+str(req.get('body',''))]
    # VI: Chuyển dữ liệu sang vector số để đưa vào mô hình hoặc chỉ mục.
    def vector(self,rows):return torch.tensor(self.hasher.transform([self.tokens(x) for x in rows]).toarray(),dtype=torch.float32)
    # VI: Học/thống kê từ dữ liệu tham chiếu đã truyền vào, lưu trạng thái cần cho suy luận.
    def fit(self,normal):
        if len(normal)<2:raise ValueError('At least two trusted normal requests needed')
        # VI: Học cây normal, vector hóa request, tạo Adam và seed lấy batch.
        self.tree=ReducedTree().fit(normal);x=self.vector(normal);opt=torch.optim.Adam(self.ae.parameters(),lr=.001);self.ae.train();g=torch.Generator().manual_seed(42)
        # VI: Khởi tạo cấu trúc dữ liệu losses chứa các trường hoặc phần tử dùng bên dưới.
        losses=[]
        # VI: Huấn luyện Autoencoder trong 20 epoch theo cấu hình prototype.
        for _ in range(20):
            # VI: Đặt giá trị ban đầu/cấu hình total = 0.0. Đặt giá trị ban đầu/cấu hình count = 0.
            total=0.;count=0
            for ids in torch.randperm(len(x),generator=g).split(128):
                if len(ids)<2: continue # BN needs >=2
                # VI: Lấy batch, xóa gradient, tính MSE tái tạo, lan truyền ngược và cập nhật trọng số Adam.
                b=x[ids];opt.zero_grad();loss=((self.ae(b)-b)**2).mean();loss.backward();opt.step();total+=float(loss.detach())*len(ids);count+=len(ids)
            # VI: Bổ sung dữ liệu vào cấu trúc bằng losses.append.
            losses.append(total/count)
        self.ae.eval()
        with torch.no_grad(): e=((self.ae(x)-x)**2).mean(1).numpy()
        # VI: Đặt ngưỡng từ quantile lỗi tái tạo trên tập normal đã học; không phải ngưỡng paper được tái hiện đầy đủ.
        self.threshold=float(np.quantile(e,.9999999));return losses
    # VI: Kiểm tra cấu trúc trước, sau đó so lỗi tái tạo hoặc điểm truy hồi với ngưỡng đã học.
    def detect(self,req):
        if self.threshold is None:raise RuntimeError('Train first')
        ok,reason=self.tree.check(req)
        if not ok:return {'action':'BLOCK','stage':'structure','reason':reason,'mse':None,'threshold':self.threshold}
        x=self.vector([req]);self.ae.eval()
        with torch.no_grad():score=float(((self.ae(x)-x)**2).mean())
        return {'action':'BLOCK' if score>self.threshold else 'ALLOW','stage':'autoencoder','reason':'reconstruction_error','mse':score,'threshold':self.threshold}

# VI: Tạo dữ liệu hoặc đối tượng kiểm thử cố định.
def fixture():
    # VI: Tạo hoặc xử lý dữ liệu trung gian cho quy trình/ca kiểm thử này.
    def request(i):return {'url':f'/orders/{i}?page={i%3}','method':'GET','headers':{'accept':'application/json'},'body':''}
    train=[request(i) for i in range(256)]
    # VI: Khởi tạo cấu trúc dữ liệu test chứa các trường hoặc phần tử dùng bên dưới.
    test=[('unseen_numeric_id',request(1001)),('unknown_path',dict(request(1001),url='/unregistered/1001')),('unknown_method',dict(request(1001),method='DELETE')),('unknown_query',dict(request(1001),url='/orders/1001?extra=1')),('wrong_type',dict(request(1001),url='/orders/1001?page=text')),('novel_content',dict(request(1001),body='unseen synthetic sample text'))]
    return train,test

# VI: Điểm vào thực thi: đọc cấu hình, chạy quy trình của module và lưu kết quả/bằng chứng.
def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    train,cases=fixture();m=MRGPrototype();loss=m.fit(train)
    # VI: Khởi tạo cấu trúc dữ liệu r chứa các trường hoặc phần tử dùng bên dưới.
    r={'status':'SYNTHETIC_ENGINEERING_SMOKE_ONLY','paper':'https://arxiv.org/abs/2604.19471v1','training_rows':len(train),'epochs':20,'initial_epoch_loss':loss[0],'final_epoch_loss':loss[-1],'threshold':m.threshold,'schema':m.tree.schema(),'cases':[{'case':name,**m.detect(req)} for name,req in cases],'limitations':['Synthetic fixtures only; not a real detection benchmark.','Direct typed trie instead of full Map then Reduce, no rarity rules, no BFS/DFS exact reproduction or continuous update.','Field-level hashing is our interpretation; output layer linear and no batch norm at output.','No ATRDF raw JSON, no independent ground truth, no FT-ANN.']}
    out=ROOT/'results/current/mrg_smoke.json';out.write_text(json.dumps(r,indent=2),encoding='utf8');print(json.dumps(r,indent=2))
if __name__=='__main__':main()
