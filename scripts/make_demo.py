# VI: Tạo dữ liệu tổng hợp có seed để smoke test pipeline, không dùng làm kết quả ATRDF.
"""Generate synthetic SAMPLE DATA ONLY for pipeline test; not scientific evidence."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

# VI: Sinh mẫu dữ liệu giả lập theo seed cho kiểm tra kỹ thuật.
def make_sample(path,seed=42,n=400):
    # VI: Tạo bộ sinh ngẫu nhiên rng để lấy mẫu có thể tái lập.
    rng=np.random.default_rng(seed)
    labels=rng.choice(['normal','attack'],n,p=[.7,.3])
    # VI: Tạo hoặc biến đổi dữ liệu số df bằng pd.DataFrame.
    df=pd.DataFrame({'request_bytes':rng.integers(80,2500,size=n),
                     'http_method':rng.choice(['GET','POST','PUT'],size=n),
                     'endpoint_category':rng.choice(['login','products','search','profile'],size=n),
                     'client_group':rng.choice([f'session{i:02d}' for i in range(40)],size=n),
                     'label':labels})
    # VI: Xác định đường dẫn path. Tạo thư mục chứa dữ liệu hoặc kết quả cần ghi. Lưu đầu ra/bằng chứng bằng df.to_csv.
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);df.to_csv(path,index=False)
    return path
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',default='data/processed/DEMO_SYNTHETIC_ONLY.csv');ns=a.parse_args()
    print('Synthetic dataset (NOT ATRDF; do not cite results):',make_sample(ns.out))
