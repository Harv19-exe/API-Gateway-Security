"""FastText CBOW theo subword trên CPU; backend PyTorch độc lập Gensim, có đo loss thật.

Đây là implementation của nhóm: negative sampling, minibatch và SparseAdam.
Không tương đương bit với optimizer/khởi tạo Gensim; mọi kết quả phải đánh giá lại.
"""
from collections import Counter
import hashlib
import numpy as np
import torch

BACKEND = 'subword-cbow-pytorch-cpu-v1'


def subwords(word, bucket, minimum=3, maximum=6):
    """Băm FNV-1a các n-gram có biên từ, dùng được cho từ chưa gặp lúc train."""
    bounded = '<' + word + '>'
    result = []
    for start in range(len(bounded)):
        for length in range(minimum, maximum+1):
            part = bounded[start:start+length]
            if len(part) != length:
                continue
            value = 2166136261
            for byte in part.encode('utf-8'):
                value = ((value ^ byte)*16777619) & 0xffffffff
            result.append(value % bucket)
    return result


class FastText:
    """CBOW học embedding từ và character n-gram bằng mục tiêu dự đoán context thật."""

    def __init__(self, sentences, vector_size=100, window=5, epochs=5, sg=0,
                 min_count=1, workers=1, seed=42, bucket=20000, alpha=.05):
        """Khóa cấu hình trước đánh giá; alpha ghi provenance, optimizer dùng lr cố định .003."""
        if sg != 0 or workers != 1:
            raise ValueError('Backend này chỉ hỗ trợ CBOW, một worker CPU; không giả skipgram')
        torch.set_num_threads(1); torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True)
        self.vector_size, self.bucket = vector_size, bucket
        self.config = dict(backend=BACKEND, vector_size=vector_size, window=window, epochs=epochs,
                           min_count=min_count, seed=seed, bucket=bucket, subword_range=[3,6],
                           negatives=5, optimizer='SparseAdam', learning_rate=.003,
                           requested_legacy_alpha=alpha, sampling_threshold=.001)
        counts = Counter(token for sentence in sentences for token in sentence)
        self.words = sorted(token for token,count in counts.items() if count >= min_count)
        if len(self.words) < 2:
            raise ValueError('Cần ít nhất hai từ trong vocabulary để học embedding')
        self.word_index = {word:i for i,word in enumerate(self.words)}
        features = [np.array([i]+[len(self.words)+j for j in subwords(word,bucket)],dtype=np.int64)
                    for i,word in enumerate(self.words)]
        # VI: Trọng số đầu vào gồm word + subword; đầu ra chỉ vocabulary của reference normal.
        embedding = torch.nn.EmbeddingBag(len(self.words)+bucket,vector_size,mode='mean',sparse=True)
        output = torch.nn.Embedding(len(self.words),vector_size,sparse=True)
        with torch.no_grad():
            embedding.weight.uniform_(-.5/vector_size,.5/vector_size)
            output.weight.zero_()
        optimizer = torch.optim.SparseAdam([embedding.weight,output.weight],lr=.003)
        rng = np.random.default_rng(seed)
        frequencies = np.array([counts[word] for word in self.words],dtype=float)
        frequencies /= frequencies.sum()
        keep = np.minimum(1.,np.sqrt(.001/frequencies)+.001/frequencies)
        negative_probability = frequencies**.75;negative_probability/=negative_probability.sum()
        self.losses, self.training_examples = [], []
        for epoch in range(epochs):
            contexts, targets = [], []
            for sentence in sentences:
                tokens = [self.word_index[token] for token in sentence if token in self.word_index]
                tokens = [token for token in tokens if rng.random() < keep[token]]
                for position,target in enumerate(tokens):
                    radius = int(rng.integers(1,window+1))
                    neighbors = tokens[max(0,position-radius):position]+tokens[position+1:position+radius+1]
                    if neighbors:
                        contexts.append(np.concatenate([features[word] for word in neighbors]));targets.append(target)
            if not targets:
                raise ValueError('Không có context huấn luyện sau subsampling')
            order = rng.permutation(len(targets)); total_loss = 0.
            for begin in range(0,len(order),256):
                selection = order[begin:begin+256]
                bags = [contexts[int(i)] for i in selection]
                offsets = np.cumsum([0]+[len(bag) for bag in bags[:-1]])
                hidden = embedding(torch.from_numpy(np.concatenate(bags)),torch.from_numpy(offsets))
                positive = np.asarray(targets,dtype=np.int64)[selection]
                negatives = rng.choice(len(self.words),size=(len(selection),5),p=negative_probability)
                # VI: Negative trùng positive được lấy lại để mục tiêu không tự mâu thuẫn.
                for _ in range(20):
                    duplicate = negatives == positive[:,None]
                    if not duplicate.any():break
                    negatives[duplicate] = rng.choice(len(self.words),size=int(duplicate.sum()),p=negative_probability)
                if (negatives == positive[:,None]).any():
                    negatives = np.where(negatives==positive[:,None],(positive[:,None]+1)%len(self.words),negatives)
                candidates = torch.from_numpy(np.column_stack([positive,negatives]))
                logits = (hidden[:,None,:]*output(candidates)).sum(-1)
                loss = (torch.nn.functional.softplus(-logits[:,0])+
                        torch.nn.functional.softplus(logits[:,1:]).sum(1)).mean()
                optimizer.zero_grad();loss.backward();optimizer.step()
                total_loss += float(loss.detach())*len(selection)
            self.losses.append(total_loss/len(targets));self.training_examples.append(len(targets))
            print(f'CBOW epoch {epoch+1}/{epochs}: examples={len(targets)}, loss={self.losses[-1]:.6f}',flush=True)
        self.input = embedding.weight.detach().numpy().copy()
        self.wv = self
        self._cache = {}
        if not np.isfinite(self.input).all() or self.losses[-1] >= self.losses[0]:
            raise RuntimeError('Embedding không hữu hạn hoặc loss không giảm; không chấp nhận model')

    def __getitem__(self, word):
        """Suy luận từ learned word/subword; OOV không được gán nhãn/quyết định giả."""
        if word not in self._cache:
            ids = [len(self.words)+i for i in subwords(word,self.bucket)]
            if word in self.word_index:ids.insert(0,self.word_index[word])
            self._cache[word] = self.input[ids].mean(0) if ids else np.zeros(self.vector_size,dtype=np.float32)
        return self._cache[word]
