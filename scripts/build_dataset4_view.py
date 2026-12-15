# VI: Tạo CSV riêng dataset 4 để dùng làm baseline S0.
"""Keep dataset-4 source family separate for the primary S0 within-train holdout."""
import argparse
from pathlib import Path
import pandas as pd


# VI: Tạo tập con dataset 4 theo nguồn và ghi CSV.
def build(src: Path, dest: Path, family='dataset_4'):
    # VI: Đọc dữ liệu/cấu hình lưu trữ vào frame bằng pd.read_csv.
    frame = pd.read_csv(src)
    if 'source_dataset' not in frame:
        # VI: Dừng xử lý và báo lỗi để không tiếp tục với trạng thái không hợp lệ.
        raise ValueError('Input missing source_dataset')
    selected = frame.loc[frame.source_dataset == family].drop(columns=['source_dataset'])
    if selected.empty or selected.label.nunique() != 2:
        # VI: Dừng xử lý và báo lỗi để không tiếp tục với trạng thái không hợp lệ.
        raise ValueError(f'Invalid dataset selection {family}')
    # VI: Tạo thư mục chứa dữ liệu hoặc kết quả cần ghi.
    dest.parent.mkdir(parents=True, exist_ok=True)
    # VI: Lưu đầu ra/bằng chứng bằng selected.to_csv.
    selected.to_csv(dest, index=False)
    return len(selected)

if __name__ == '__main__':
    # VI: Tạo bộ đọc tham số dòng lệnh p.
    p = argparse.ArgumentParser()
    # VI: Khai báo tùy chọn dòng lệnh cho người chạy thí nghiệm.
    p.add_argument('--csv', default='data/processed/atrdf_s0_train_only.csv')
    # VI: Khai báo tùy chọn dòng lệnh cho người chạy thí nghiệm.
    p.add_argument('--out', default='data/processed/atrdf_dataset4_s0.csv')
    # VI: Khai báo tùy chọn dòng lệnh cho người chạy thí nghiệm.
    p.add_argument('--dataset', default='dataset_4')
    a = p.parse_args()
    print('Selected rows:', build(Path(a.csv), Path(a.out), a.dataset))
