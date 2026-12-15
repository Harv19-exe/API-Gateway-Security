# Run in root folder; dataset.zip must be present. Requires Windows Python 3.12 + 7-Zip.
# VI: Dừng script khi xảy ra lỗi PowerShell.
$ErrorActionPreference = 'Stop'
# VI: Xác định Python trong môi trường ảo.
$python = '.\.venv\Scripts\python.exe'
# VI: Kiểm tra điều kiện bắt buộc; báo lỗi và dừng nếu không thỏa.
if (-not (Test-Path $python)) { throw 'Create .venv and pip install -r requirements.txt first' }
# VI: Chạy kiểm thử trước khi xử lý dữ liệu.
& $python -m pytest -q
# VI: Kiểm tra điều kiện bắt buộc; báo lỗi và dừng nếu không thỏa.
if ($LASTEXITCODE -ne 0) { throw 'Tests failed' }
# VI: Gọi script giải nén ATRDF nguyên bản.
& '.\scripts\extract_atrdf_windows.ps1' -DatasetZip '.\dataset.zip'
# VI: Kiểm tra điều kiện bắt buộc; báo lỗi và dừng nếu không thỏa.
if ($LASTEXITCODE -and $LASTEXITCODE -ne 0) { throw 'Extract failed' }
# VI: Trích đặc trưng request-only và lưu CSV/audit.
& $python scripts\prepare_atrdf.py --json-dir data\raw\ATRDF_json --csv-out data\processed\atrdf_s0_train_only.csv --audit-out results\real\atrdf_audit.json --source-zip dataset.zip
# VI: Kiểm tra điều kiện bắt buộc; báo lỗi và dừng nếu không thỏa.
if ($LASTEXITCODE -ne 0) { throw 'Prepare failed' }
# VI: Tính thống kê mô tả trên CSV.
& $python scripts\analyze_prepared.py --csv data\processed\atrdf_s0_train_only.csv --out results\real\eda_summary.json
# VI: Kiểm tra điều kiện bắt buộc; báo lỗi và dừng nếu không thỏa.
if ($LASTEXITCODE -ne 0) { throw 'EDA failed' }
# VI: Tạo tập con dataset 4 phục vụ S0.
& $python scripts\build_dataset4_view.py --csv data\processed\atrdf_s0_train_only.csv --out data\processed\atrdf_dataset4_s0.csv
# VI: Kiểm tra điều kiện bắt buộc; báo lỗi và dừng nếu không thỏa.
if ($LASTEXITCODE -ne 0) { throw 'Subset failed' }
# VI: Huấn luyện và đánh giá baseline S0 theo cấu hình khóa.
& $python scripts\train_baseline.py --csv data\processed\atrdf_dataset4_s0.csv --label label --positive-label attack --features request_bytes http_method endpoint_category url_length query_param_count body_bytes header_count path_depth --attack-type attack_type --seed 42 --out-dir results\real\s0_dataset4
# VI: Kiểm tra điều kiện bắt buộc; báo lỗi và dừng nếu không thỏa.
if ($LASTEXITCODE -ne 0) { throw 'Training failed' }
