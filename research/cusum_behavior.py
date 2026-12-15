# VI: CUSUM một phía: tích lũy phần vượt drift, so với ngưỡng và kiểm tra trên chuỗi điểm mô phỏng.
"""R08: one-sided CUSUM for ordered risk scores; synthetic verification only."""
from dataclasses import dataclass
from pathlib import Path
import argparse,json
import numpy as np

# VI: Trạng thái tích lũy điểm theo chuỗi sự kiện cho một client; không tự chứng minh hành vi tấn công.
@dataclass
class CUSUM:
    # VI: Mức risk nền kỳ vọng; phần điểm vượt drift mới tích lũy qua các sự kiện.
    drift:float
    # VI: Ngưỡng phát cảnh báo khi tổng tích lũy vượt giới hạn.
    threshold:float
    # VI: Điểm tích lũy hiện tại, khởi tạo bằng 0.
    score:float=0.
    # VI: Thời điểm sự kiện trước, dùng kiểm tra thứ tự và khoảng nghỉ.
    last_time:float|None=None
    # VI: Khoảng nghỉ tối đa 60 giây; sau đó bắt đầu lại chuỗi tích lũy.
    max_gap:float=60.
    # VI: Kiểm tra cấu hình sau khi dataclass khởi tạo.
    def __post_init__(self):
        # VI: Từ chối cấu hình không hữu hạn, drift/ngưỡng âm hoặc khoảng nghỉ không dương.
        if not (np.isfinite([self.drift,self.threshold,self.max_gap]).all() and self.drift>=0 and self.threshold>=0 and self.max_gap>0):raise ValueError('invalid configuration')
    # VI: Cập nhật điểm CUSUM theo risk và drift, xử lý thời gian idle theo cấu hình.
    def update(self,risk:float,ts:float):
        # VI: Risk phải nằm trong [0,1] và thời điểm phải hữu hạn.
        if not (np.isfinite(risk) and 0<=risk<=1 and np.isfinite(ts)):raise ValueError('invalid event')
        # VI: Chỉ so thời điểm khi đã nhận ít nhất một sự kiện.
        if self.last_time is not None:
            # VI: Không chấp nhận sự kiện có timestamp lùi so với sự kiện trước.
            if ts<self.last_time:raise ValueError('out-of-order event')
            # VI: Đặt điểm về 0 nếu client nghỉ lâu hơn max_gap.
            if ts-self.last_time>self.max_gap:self.score=0.
        # VI: Công thức CUSUM một phía: S(t) = max(0, S(t-1) + risk - drift). Cập nhật mốc thời gian.
        self.last_time=ts;self.score=max(0.,self.score+risk-self.drift)
        # VI: Phát cảnh báo nếu điểm tích lũy vượt ngưỡng; chưa đồng nghĩa tấn công thật.
        return self.score>self.threshold

def scores(rows,drift):
    # VI: Tạo hoặc biến đổi dữ liệu số out bằng np.zeros_like. Tạo hoặc biến đổi dữ liệu số s bằng np.zeros.
    out=np.zeros_like(rows);s=np.zeros(len(rows))
    for t in range(rows.shape[1]):
        # VI: Áp dụng công thức CUSUM đồng thời cho tất cả chuỗi, lưu kết quả ở cột thời gian t.
        s=np.maximum(0,s+rows[:,t]-drift);out[:,t]=s
    return out

# VI: Chọn ngưỡng thực nghiệm từ chuỗi calibration theo ngân sách cảnh báo.
def empirical_threshold(s,budget=.01):
    # VI: Lấy đỉnh điểm của từng chuỗi calibration, sau đó chọn ngưỡng theo ngân sách cảnh báo trên chuỗi.
    a=np.sort(np.max(s,axis=1));return float(a[len(a)-int(np.floor(budget*len(a)))-1])

# VI: Đánh giá đầu vào theo cấu hình hiện tại và tổng hợp kết quả.
def evaluate(benign,shift,threshold,change):
    alerts=shift>threshold;early=alerts[:,:change].any(axis=1);post=alerts[:,change:];det=~early&post.any(axis=1);delays=np.argmax(post[det],axis=1)+1 if det.any() else np.array([])
    return {'threshold':threshold,'benign_streams':len(benign),'false_alert_streams':int((benign>threshold).any(axis=1).sum()),'false_alert_stream_rate':float((benign>threshold).any(axis=1).mean()),'shift_streams':len(shift),'early_alerts':int(early.sum()),'post_change_detected_without_early':int(det.sum()),'detection_rate_all_shift_streams':float(det.mean()),'median_delay_events':float(np.median(delays)) if len(delays) else None}

# VI: Điểm vào thực thi: đọc cấu hình, chạy quy trình của module và lưu kết quả/bằng chứng.
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=a.out
    if out.exists():raise FileExistsError(out)
    rng=np.random.default_rng(2603);n=100;change=40;cal=rng.beta(2,8,(500,n));benign=rng.beta(2,8,(500,n));shift=rng.beta(2,8,(300,n));shift[:,change:]=rng.beta(3,7,(300,n-change));drift=float(cal.mean()+.05)
    cs=[scores(x,drift) for x in (cal,benign,shift)];th=empirical_threshold(cs[0]);it=empirical_threshold(cal)
    # VI: Khởi tạo cấu trúc dữ liệu result chứa các trường hoặc phần tử dùng bên dưới.
    result={'scope':'Synthetic independent beta-distributed score streams, not ATRDF temporal observations or SwarmReconGuard reproduction. No client/campaign inference.','seed':2603,'events_per_stream':n,'change_after_events':change,'calibration_streams':len(cal),'drift':drift,'budget_per_stream':.01,'models':{'instantaneous':evaluate(benign,shift,it,change),'CUSUM':evaluate(cs[1],cs[2],th,change)}}
    out.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
