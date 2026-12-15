# API Gateway Security

Sản phẩm lab localhost cho đề tài phát hiện và ngăn chặn tấn công API bằng ML và Behavioral Analytics.
**Mặc định: BUSINESS-normal-hybrid-20261208, miền CRUD lab synthetic. Chờ chủ dự án nghiệm thu. Visual QA/ảnh thật và toàn bộ pytest lịch sử chưa hoàn tất.**

## Chạy trên Windows

Cần **CPython 3.10 64-bit** cho bộ offline đã kiểm chứng, không cần GPU hay quyền admin.
Giải nén source; model thật đã kèm trong `models/hybrid/`, không cần raw dataset để phục vụ.

Nếu có mạng, mở CMD trong source:

```bat
Run.cmd
```

Nếu dùng offline, giải nén `API_Gateway_Offline_Windows.zip`, chạy:

```bat
InstallOffline.cmd "đường dẫn thư mục API_Gateway_Security"
```

Sau đó mở `Run.cmd` và truy cập **http://127.0.0.1:8765**. Ctrl+C hoặc `Stop.cmd` dừng server.
Nếu giải nén hai thư mục `API_Gateway_Security` và `API_Gateway_Offline_Windows` cạnh nhau,
`Run.cmd` tự nhận wheelhouse, kiểm SHA-256 rồi cài offline khi thiếu dependency.
Launcher tái dùng `.venv`, kiểm tra phiên bản rồi chỉ cài khi thiếu; không pip install mỗi lần.
Bộ offline không kèm Python hệ thống. Các wheel có hash và cài bằng `--no-index --require-hashes`.

```bat
Test.cmd --core
Test.cmd
```

`--core` chạy core unittest, gồm kiểm thử model thật và các ca thành phần. Lệnh mặc định yêu cầu
pytest đầy đủ; nếu thiếu dependency sẽ báo lỗi, không âm thầm coi core suite là toàn bộ regression.
Dependency Gensim/pytest nghiên cứu lịch sử chưa đủ trong bộ offline runtime.

Có thể kiểm tra provenance dataset khi chạy:

```bat
Run.cmd --profile csic "đường dẫn thư mục CSIC2010"
Run.cmd --mode lab-block
```

`CSIC_DATA` là cấu hình dataset tùy chọn. `GATEWAY_WHEELHOUSE` chỉ định wheelhouse có
`SHA256SUMS.txt` ở thư mục cha. Lệnh tương đương: `.venv\Scripts\python -m alpha.launch`.
Python 3.12 có thể cài các pin runtime từ mạng, nhưng bộ wheel offline chỉ kiểm chứng 3.10/Windows AMD64.

Port bận được báo rõ, không tự dừng process khác. Có thể chạy riêng và dừng đúng phiên:

```bat
Run.cmd --port 8766 --db runtime/lab.sqlite3
Stop.cmd --port 8766
```

`Stop.cmd` gửi yêu cầu để server của đúng thư mục source tự thoát, không cần quyền taskkill.
Receipt cục bộ chỉ được tạo sau khi server khởi động. Server lịch sử không đăng ký kênh này
phải dừng bằng cửa sổ chạy gốc/quyền quản lý thông thường; lệnh không tìm và kill PID bên ngoài.

## Sử dụng

Sáu khu vực: Tổng quan, Kiểm thử request, Security Events, Mô hình ML, Behavioral Analytics và Backend.
Counter/biểu đồ, risk, latency, filter/page/detail, trạng thái DB và context CUSUM đọc API thật.
Thời gian UI là UTC+7. Không có CDN, font ngoài, chart ngẫu nhiên hoặc lịch sử mẫu nạp sẵn.

Monitor mặc định: ML/CUSUM chỉ đề xuất, request hợp lệ vẫn ALLOW. Lab Block thực thi chặn theo
model trong lab; profile CSIC có thể chặn nhầm nghiệp vụ ngoài miền nghiên cứu. Giới hạn URL 8192 ký tự và body
64 KiB luôn áp dụng; BLOCK do giới hạn là rule, không phải ML. Risk là rank, không phải xác suất.

Backend ASGI cùng process có danh mục và CRUD đơn hàng SQLite thật; không có upstream Internet.
Mọi thao tác ghi đi qua Gateway:

| API | Body / tác dụng |
| --- | --- |
| GET /gateway/products | Danh mục |
| GET /gateway/orders | Đọc đơn |
| POST /gateway/orders | `{"product_id":1,"quantity":1}` |
| PATCH /gateway/orders/{id} | `{"quantity":2}` |
| DELETE /gateway/orders/{id} | Xóa đơn |

HTTP Gateway 200 nghĩa là ALLOW; xem `backend_status` để biết nghiệp vụ 201/404/422.
BLOCK không gọi backend. Trước forwarding, Gateway ghi PENDING và hoàn tất cùng event ID;
restart đánh dấu ý định chưa hoàn tất là ERROR/recovery_incomplete. Nếu backend đã commit mà
response/audit hoàn tất thất bại, kiểm tra đơn trước khi retry: hai DB không có transaction chung.

DB tại `runtime/` giữ sự kiện và đơn qua restart. CUSUM tối đa 256 client, hết hạn sau 60 giây idle,
reset khi restart. X-Demo-Client là ID lab có thể thay đổi, không phải tài khoản tin cậy.
Audit băm route/client; không lưu raw payload/cookie/token. Admin API chỉ dùng cục bộ, không có
xác thực tài khoản, không công bố Internet. Có kiểm raw Host/origin và CSP; Starlette đã nâng từ 1.0.0 lên 1.3.1 (vá GHSA-86qp-5c8j-p5mr / CVE-2026-48710 và các advisory 1.0.x/1.1.x/1.2.x đã công bố tại OSV) cùng AnyIO 4.14.2; giữ mitigation tầng ứng dụng nhưng không mặc định miễn nhiễm với lỗ hổng mới phát sinh sau thời điểm kiểm tra.

## Mô hình và kết quả

MRG prototype giữ trie theo kiểu + FeatureHasher + AE 256-128-64-16-64-128-256, BatchNorm,
Adam/20 epoch. FastText-style CBOW subword 3..6, 100 chiều, negative sampling được train thật
bằng backend PyTorch của nhóm; optimizer/khởi tạo khác Gensim, không tuyên bố bit parity hoặc tái hiện paper.
Inference dùng trọng số NPZ, NumPy CPU và exact cosine k=3; không cần Torch/Gensim lúc phục vụ.
Reference/rank/calibration normal-only 6000/3000/3000, split seed42 khóa; test không dùng để fit/ngưỡng.

Trên **CSIC test đã quan sát, chỉ exploratory**: Hybrid F1 78,898%, recall 66,156%, precision 97,719%,
FPR **1,075%**, chưa đạt ≤1%. Không đổi threshold để đạt FPR. Chấm batch/online đã kiểm parity.
CUSUM hiệu chỉnh bootstrap synthetic; chưa có trace hành vi thực có ground truth. HNSW chưa cài được;
exact không được gọi là ANN. Chỉ một model seed42 được phục vụ; seed43/44 dùng sensitivity ngoài source.

## Cấu trúc và tái lập

- `alpha/`: Gateway, UI HTML/CSS/JS, nghiệp vụ, loader và inference portable.
- `models/hybrid/`: trọng số thật, manifest/provenance và kết quả đánh giá phiên bản.
- `research/`: protocol và thí nghiệm; `train_product.py`/`evaluate_product.py` cho backend hiện tại.
- `scripts/`, `tests/`: tiện ích, giữ nguyên 20 test gốc và thêm core unittest.
- `gateway_demo/`, fixture S0/S1: phục vụ regression lịch sử, không phải dashboard chính.
- `requirements_runtime.txt`: pin phục vụ; `requirements_training_cpu.txt`: môi trường train đã chạy.
  `requirements_refinement.txt` giữ cấu hình Gensim/Torch lịch sử, không phải runtime hiện tại.

Bằng chứng và bảng C16-01..C21-05 nằm trong ZIP Evidence. Không có ảnh mock thay ảnh nghiệm thu.
Chỉ sau khi chủ dự án chấp nhận sản phẩm mới thực hiện báo cáo, slide hoặc hồ sơ học thuật.

## Khắc phục risk=1 trên nghiệp vụ

Profile CSIC cũ không được fit cho `/products`/`/orders`: FT rank và structure rank đều1, fusion max thực sự1.
Header vận chuyển cũng làm thay đổi AE; đây là domain shift được đo, không phải rounding. Giữ nguyên artifact
CSIC tại models/hybrid và chọn tường minh `Run.cmd --profile csic` khi đối chiếu nghiên cứu.

Mặc định mới `--profile business` nạp models/business: FT/AE/trie học thật từ normal CRUD lab, JSON kiểu/ID
canonical, transport header không là đặc trưng. JSON strings/unknown keys/types/query/path vẫn được chấm;
không có hardcode ALLOW endpoint. Raw/rank/fused/OOV trả ở diagnostics và lưu cùng event.
Ngưỡng0.8 lấy từ normal calibration riêng, không thay ngưỡng CSIC0.995 hoặc tune test.
CUSUM drift0.81/ngưỡng1, chỉ cảnh báo trong profile lab; ML quyết định LabBlock.

Holdout lab300normal/240novelty synthetic:0FP/0FN trong bộ này, cùng các template API/kiểu đã học;
không phải unseen-API/corpus/production. Session/giá trị wire tách riêng nhưng feature canonical có trùng
chủ đích. CSIC FPR1.075% vẫn NOT_MET; không dùng kết quả lab thay thế chỉ số nghiên cứu.

Nếu mở lại DB cũ, event/đơn không mất. Counter/biểu đồ gồm toàn bộ DB qua nhiều model; xem model và
diagnostics của từng event. Phiên bản cũ đang chạy không tự nhận model mới: gói ZIP mới được kiểm trên
port riêng, không ghi đè source hay DB của phiên người dùng. Chi tiết ROOT_CAUSE_ANALYSIS/FINAL_VALIDATION
ở gói Evidence. UI01 độc lập và chưa được tích hợp; chất lượng thẩm mỹ vẫn chờ chủ dự án đánh giá.
