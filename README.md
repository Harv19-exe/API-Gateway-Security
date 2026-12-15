# API Gateway Security

Nhóm 06 — Phát hiện và ngăn chặn các hành vi tấn công API bằng Machine Learning và Behavioral Analytics.

## Chạy trên Windows

1. Tải source (Code → Download ZIP), giải nén.
2. Cài Python 3.10 hoặc 3.12 64-bit nếu chưa có. Cần Internet để cài thư viện lần đầu.
3. Chạy `Run.cmd`, đợi server khởi động.
4. Mở http://127.0.0.1:8765 trong trình duyệt.
5. Dừng bằng Ctrl+C trong cửa sổ chạy hoặc `Stop.cmd`.

Mặc định Monitor; để thực thi chặn ML trong môi trường lab, chạy `Run.cmd --mode lab-block`.
Trọng số đã đóng gói, không cần huấn luyện lại hoặc tải dataset. SQLite và môi trường Python được tạo khi chạy.

## Cấu trúc

- `alpha/`: Gateway, dashboard, backend, xử lý và nạp mô hình.
- `research/`: tiền xử lý request và CUSUM dùng khi chạy.
- `models/`: manifest và trọng số đã huấn luyện cho hai profile business/CSIC.
- `bootstrap.py`, `requirements_runtime.txt`: cài đặt và kiểm tra môi trường chạy.

Chỉ dùng bản local này trên localhost. Không mở trực tiếp admin API ra Internet. Demo cloud giới hạn quyền và được triển khai riêng từ nhánh main.

**Demo trực tuyến:** https://api-gateway-security-demo.onrender.com
