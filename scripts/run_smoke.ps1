# VI: Dừng script khi xảy ra lỗi PowerShell.
$ErrorActionPreference = 'Stop'
# VI: Xác định thư mục gốc của dự án.
$root = Split-Path -Parent $PSScriptRoot
# VI: Đổi thư mục làm việc về thư mục gốc.
Set-Location $root
# VI: Xác định Python trong môi trường ảo.
$py = Join-Path $root '.venv\Scripts\python.exe'
# VI: Kiểm tra điều kiện bắt buộc; báo lỗi và dừng nếu không thỏa.
if (-not (Test-Path $py)) { throw "Missing Python virtual environment: $py" }
# VI: Chạy kiểm thử trước khi xử lý dữ liệu.
& $py -m pytest -q
# VI: Kiểm tra điều kiện bắt buộc; báo lỗi và dừng nếu không thỏa.
if ($LASTEXITCODE -ne 0) { throw 'Tests failed' }
# VI: Tạo dữ liệu tổng hợp chỉ dùng smoke test.
& $py scripts\make_demo.py --out data\processed\DEMO_SYNTHETIC_ONLY.csv
# VI: Kiểm tra điều kiện bắt buộc; báo lỗi và dừng nếu không thỏa.
if ($LASTEXITCODE -ne 0) { throw 'Synthetic generation failed' }
# VI: Kiểm kê các file ATRDF.
& $py scripts\inventory.py --data-dir data\raw\ATRDF --out results\real\atrdf_inventory.json
# VI: Kiểm tra điều kiện bắt buộc; báo lỗi và dừng nếu không thỏa.
if ($LASTEXITCODE -ne 0) { throw 'ATRDF inventory failed' }
# VI: Thống kê CSV mô phỏng.
& $py scripts\profile_csv.py --csv data\processed\DEMO_SYNTHETIC_ONLY.csv --label label --out results\demo_only\profile.json
# VI: Kiểm tra điều kiện bắt buộc; báo lỗi và dừng nếu không thỏa.
if ($LASTEXITCODE -ne 0) { throw 'Profile failed' }
# VI: Huấn luyện pipeline S0 trên dữ liệu mô phỏng.
& $py scripts\train_baseline.py --csv data\processed\DEMO_SYNTHETIC_ONLY.csv --label label --positive-label attack --features request_bytes http_method endpoint_category --group-col client_group --out-dir results\demo_only\baseline --demo-only
# VI: Kiểm tra điều kiện bắt buộc; báo lỗi và dừng nếu không thỏa.
if ($LASTEXITCODE -ne 0) { throw 'S0 training failed' }
# VI: Hiển thị kết quả smoke test; không phải kết quả ATRDF thật.
Write-Host 'S0 synthetic smoke PASS (NOT ATRDF / NOT MRG)'
