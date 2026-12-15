"""Inference model Hybrid thật từ trọng số NPZ đã xác minh; không cần Torch/Gensim lúc phục vụ."""
import hashlib
import json
from pathlib import Path
import numpy as np
from sklearn.feature_extraction import FeatureHasher
from research import request_core as p


def ngrams(word,bucket):
    """Cùng FNV-1a/subword 3..6 với backend train; suy luận OOV bằng trọng số đã học."""
    bounded='<'+word+'>';result=[]
    for start in range(len(bounded)):
        for length in range(3,7):
            part=bounded[start:start+length]
            if len(part)!=length:continue
            value=2166136261
            for byte in part.encode('utf-8'):value=((value^byte)*16777619)&0xffffffff
            result.append(value%bucket)
    return result


class PortableHybrid:
    """FastText-style CBOW đã train + AE MRG prototype + trie, hợp nhất rank normal-only."""

    def __init__(self,meta,arrays):
        """Nạp mảng số và cấu hình đã cố định, không huấn luyện theo request online."""
        self.meta,self.arrays=meta,arrays
        self.threshold=meta.get('threshold',1.)
        self.drift=meta.get('behavior_drift',0.)
        self.behavior_threshold=meta.get('behavior_threshold',1.)
        self.words={word:i for i,word in enumerate(meta['vocabulary'])}
        self.input=arrays['ft_input'];self.bucket=meta['fasttext']['bucket']
        self.reference=arrays.get('reference')
        self.rank={k:arrays['rank_'+k] for k in ('ft','ae','structure') if 'rank_'+k in arrays}
        self.hasher=FeatureHasher(n_features=256,input_type='string');self.cache={}
        self.tree=self._tree(meta['tree'])

    @classmethod
    def load(cls,folder):
        """Xác minh SHA trước giải nén NPZ, từ chối pickle và mảng không hữu hạn."""
        folder=Path(folder);meta=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
        raw=(folder/'weights.npz').read_bytes()
        if hashlib.sha256(raw).hexdigest()!=meta['weights_sha256']:
            raise ValueError('Model weights checksum mismatch')
        with np.load(folder/'weights.npz',allow_pickle=False) as saved:
            arrays={key:saved[key] for key in saved.files}
        if any(not np.isfinite(array).all() for array in arrays.values()):
            raise ValueError('Model contains invalid values')
        return cls(meta,arrays)

    def _tree(self,node):
        """Khôi phục trie từ JSON thuần; không unpickle code hay đối tượng tùy ý."""
        return dict(methods=node['methods'],children={(x['kind'],x['value']):self._tree(x['node']) for x in node['children']})

    def structure(self,row):
        """Kiểm tra method/path/query type giống ReducedTree của prototype gốc."""
        parts,method,query=p.parse(row);node=self.tree
        for segment in parts:
            key=p.path_key(segment)
            if key not in node['children']:return 1.
            node=node['children'][key]
        if method not in node['methods']:return 1.
        for key,value in query:
            if key not in node['methods'][method] or p.kind(value) not in node['methods'][method][key]:return 1.
        return 0.

    def word(self,token):
        """Lấy trung bình learned word/subword, giới hạn cache cho request liên tục chứa OOV mới."""
        if token not in self.cache:
            ids=[len(self.words)+value for value in ngrams(token,self.bucket)]
            if token in self.words:ids.insert(0,self.words[token])
            value=self.input[ids].mean(0) if ids else np.zeros(self.input.shape[1],dtype=np.float32)
            if len(self.cache)>=20000:self.cache.clear()
            self.cache[token]=value
        return self.cache[token]

    def embed(self,sentences):
        """Vector request là trung bình vector token theo preprocessing đã khóa."""
        return np.asarray([np.mean([self.word(token) for token in tokens],axis=0) for tokens in sentences],dtype=np.float32)

    def ae(self,x):
        """Forward Linear → BatchNorm eval → ReLU; kiến trúc và trọng số được export từ AE thật."""
        # VI: Float64 cho phép suy luận đơn lẻ/batch nhất quán hơn qua BLAS khác nhau.
        value=np.asarray(x,dtype=np.float64)
        for layer,index in enumerate([0,3,6,9,12,15]):
            value=value@self.arrays[f'ae_net.{index}.weight'].T+self.arrays[f'ae_net.{index}.bias']
            if layer<5:
                base=f'ae_net.{index+1}.'
                value=(value-self.arrays[base+'running_mean'])/np.sqrt(self.arrays[base+'running_var']+np.float32(1e-5))
                value=value*self.arrays[base+'weight']+self.arrays[base+'bias']
                value=np.maximum(value,0)
        return value

    def raw(self,rows):
        """Tính khoảng cách exact, reconstruction MSE và bất thường cấu trúc theo batch."""
        result={k:[] for k in ('ft','ae','structure')}
        for start in range(0,len(rows),128):
            batch=rows[start:start+128]
            vectors=self.embed([p.lex(p.payload(row,True)) or ['empty'] for row in batch]).astype(np.float64)
            vectors/=np.maximum(np.linalg.norm(vectors,axis=1,keepdims=True),1e-12)
            distances=np.clip(1-vectors@self.reference.T,0,2)
            # VI: Lượng tử hóa số học 1e-10 trước rank để sai số BLAS không làm lệch tie.
            result['ft'].extend(np.round(np.partition(distances,2,axis=1)[:,:3].mean(1),10))
            tokens=[['H:'+str(k).lower()+'='+str(v) for k,v in sorted(row.get('headers',{}).items()) if str(k).lower() not in {'attack_tag','x-attack-tag'}]+
                    ['QP:'+k+'='+v for k,v in p.parse(row)[2]]+['B:'+str(row.get('body',''))] for row in batch]
            x=self.hasher.transform(tokens).toarray().astype(np.float32)
            result['ae'].extend(np.round(((self.ae(x)-x)**2).mean(1),10))
            result['structure'].extend(self.structure(row) for row in batch)
        return {k:np.asarray(v) for k,v in result.items()}

    def fuse(self,raw):
        """Rank max theo phân phối normal rank riêng; không phải xác suất tấn công."""
        return np.maximum.reduce([p.ranks(self.rank[k],raw[k]) for k in ('ft','ae','structure')])

    def score(self,row):
        """Suy luận request thật, trả risk và điểm từng nhánh để giải thích."""
        raw=self.raw([row]);components={k:float(p.ranks(self.rank[k],v)[0]) for k,v in raw.items()}
        return max(components.values()),components

    def explain(self,row):
        """Đo raw/rank/fusion và OOV; dùng cùng nhánh tính toán với score để đối chiếu online."""
        raw={k:float(v[0]) for k,v in self.raw([row]).items()}
        normalized={k:float(p.ranks(self.rank[k],[v])[0]) for k,v in raw.items()}
        tokens=p.lex(p.payload(row,True)) or ['empty']
        return dict(raw=raw,normalized=normalized,fused=max(normalized.values()),
                    oov_fraction=sum(t not in self.words for t in tokens)/len(tokens),
                    domain=self.meta.get('domain','csic'),version=self.meta['version'])
