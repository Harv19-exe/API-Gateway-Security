# VI: Prototype MRG hai pha: Map cây literal rồi Reduce theo kiểu tham số và ngữ cảnh, không phải bản tái hiện đầy đủ paper.
"""Two-stage literal Map then typed Reduce schema, inspired by MRG sections IV–V.
Implementation choices (not author code): numeric/UUID/email typing, count-based rarity,
context-preserving merges. No literal examples exported; no online learning.
"""
from dataclasses import dataclass,field
from collections import Counter
import re
from research.mrg_prototype import parse,kind

EMAIL=re.compile(r'[^@\s/]+@[^@\s/]+\.[^@\s/]+\Z')
# VI: Chuyển literal động thành khóa kiểu; giữ literal tĩnh để bảo toàn ngữ cảnh.
def segment_key(value):
    t=kind(value)
    if t=='string' and EMAIL.fullmatch(value):t='email'
    return ('literal',value) if t=='string' else ('typed',t)

# VI: Node cây Map giữ nguyên literal và số lần xuất hiện.
@dataclass
class LiteralNode:
    # VI: Đặt giá trị ban đầu/cấu hình count = 0.
    count:int=0
    children:dict=field(default_factory=dict)
    methods:dict=field(default_factory=dict)

# VI: Node cây Reduce lưu metadata và nhánh đã gộp.
@dataclass
class ReducedNode:
    # VI: Đặt giá trị ban đầu/cấu hình count = 0.
    count:int=0
    # VI: Đặt giá trị ban đầu/cấu hình distinct = 0.
    distinct:int=0
    # VI: Đặt giá trị ban đầu/cấu hình min_length = 0.
    min_length:int=0
    # VI: Đặt giá trị ban đầu/cấu hình max_length = 0.
    max_length:int=0
    children:dict=field(default_factory=dict)
    methods:dict=field(default_factory=dict)

# VI: Hai bước Map/Reduce cấu trúc request normal, bảo toàn ngữ cảnh.
class MapReduceSchema:
    # VI: Khởi tạo tham số, trạng thái và thành phần nội bộ của đối tượng.
    def __init__(self,min_support=1):
        if min_support<1:raise ValueError('min_support must be positive')
        self.min_support=min_support;self.literal=LiteralNode();self.reduced=None
    # VI: Dựng cây literal từ request normal và đếm tần suất đường dẫn, method, kiểu query.
    def map(self,rows):
        self.literal=LiteralNode();self.reduced=None
        for req in rows:
            parts,method,query=parse(req);n=self.literal;n.count+=1
            for seg in parts:
                n=n.children.setdefault(seg,LiteralNode());n.count+=1
            bucket=n.methods.setdefault(method,{'count':0,'query':Counter()});bucket['count']+=1
            # VI: Bổ sung dữ liệu vào cấu trúc bằng bucket['query'].update.
            bucket['query'].update(set((k,kind(v)) for k,v in query))
        return self
    # VI: Gộp các nhánh cùng kiểu theo ngữ cảnh; tổng hợp count và metadata.
    def reduce(self):
        # VI: Gộp một nhóm node tương thích rồi đệ quy xuống node con.
        def merge(items):
            n=ReducedNode(count=sum(x.count for _,x in items),distinct=len(set(k for k,_ in items)),min_length=min(len(k) for k,_ in items),max_length=max(len(k) for k,_ in items));groups={}
            for _,x in items:
                for k,c in x.children.items():groups.setdefault(segment_key(k),[]).append((k,c))
                for method,bucket in x.methods.items():
                    dst=n.methods.setdefault(method,{'count':0,'query':Counter()});dst['count']+=bucket['count'];dst['query'].update(bucket['query'])
            n.children={k:merge(v) for k,v in groups.items()};return n
        self.reduced=merge([('',self.literal)]);return self
    # VI: Học/thống kê từ dữ liệu tham chiếu đã truyền vào, lưu trạng thái cần cho suy luận.
    def fit(self,rows):return self.map(rows).reduce()
    # VI: Đối chiếu đầu vào với cấu trúc hoặc điều kiện đã học; trả kết quả và lý do.
    def check(self,req):
        if self.reduced is None:raise RuntimeError('reduce first')
        parts,method,query=parse(req);n=self.reduced
        for seg in parts:
            n=n.children.get(segment_key(seg))
            if n is None:return False,'unknown_path'
            if n.count<self.min_support:return False,'rare_path'
        bucket=n.methods.get(method)
        if bucket is None:return False,'unknown_method'
        if bucket['count']<self.min_support:return False,'rare_method'
        for k,v in query:
            if bucket['query'].get((k,kind(v)),0)<self.min_support:return False,'unknown_or_rare_query_type'
        return True,'schema_match'
    # VI: Đếm node trước/sau Reduce và số request tham chiếu.
    def stats(self):
        # VI: Duyệt đệ quy cây để thu thập kết quả hoặc đếm node.
        def walk(n):return 1+sum(walk(c) for c in n.children.values())
        if self.reduced is None:raise RuntimeError('reduce first')
        return {'literal_nodes':walk(self.literal),'reduced_nodes':walk(self.reduced),'reference_requests':self.literal.count}
