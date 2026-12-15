# Windows PowerShell: run from project root, with the original dataset.zip present.
# VI: Khai báo tham số đường dẫn ZIP và chương trình 7-Zip.
param([string]$DatasetZip = '.\dataset.zip', [string]$SevenZip = "$env:ProgramFiles\7-Zip\7z.exe")
# VI: Dừng script khi xảy ra lỗi PowerShell.
$ErrorActionPreference = 'Stop'
# VI: Kiểm tra điều kiện bắt buộc; báo lỗi và dừng nếu không thỏa.
if (-not (Test-Path $DatasetZip)) { throw "Cannot find $DatasetZip" }
# VI: Kiểm tra điều kiện bắt buộc; báo lỗi và dừng nếu không thỏa.
if (-not (Test-Path $SevenZip)) { throw "7-Zip not found at $SevenZip. Install 7-Zip or supply -SevenZip path." }
# VI: Tạo thư mục đích nếu chưa có.
New-Item -ItemType Directory -Force 'data\raw\ATRDF_archives' | Out-Null
# VI: Tạo thư mục đích nếu chưa có.
New-Item -ItemType Directory -Force 'data\raw\ATRDF_json' | Out-Null
# VI: Giải nén ZIP dữ liệu ATRDF vào thư mục archive.
Expand-Archive -LiteralPath $DatasetZip -DestinationPath 'data\raw\ATRDF_archives' -Force
# VI: Liệt kê các archive 7z để kiểm tra số lượng.
$archives = @(Get-ChildItem 'data\raw\ATRDF_archives' -Filter '*.7z')
# VI: Kiểm tra điều kiện bắt buộc; báo lỗi và dừng nếu không thỏa.
if ($archives.Count -ne 8) { throw "Expected 8 .7z archives; found $($archives.Count)" }
# VI: Xác định đường dẫn tuyệt đối của thư mục JSON.
$out = (Resolve-Path 'data\raw\ATRDF_json').Path
# VI: Duyệt từng archive 7z và giải nén.
foreach ($archive in $archives) {
    # VI: Gọi 7-Zip để giải nén archive hiện tại.
    & $SevenZip x -y $archive.FullName "-o$out" | Out-Null
    # VI: Kiểm tra điều kiện bắt buộc; báo lỗi và dừng nếu không thỏa.
    if ($LASTEXITCODE -ne 0) { throw "7-Zip extraction failed: $($archive.Name)" }
}
# VI: Liệt kê JSON đã giải nén để kiểm tra đủ tám tệp.
$jsonFiles = @(Get-ChildItem 'data\raw\ATRDF_json' -Filter 'dataset_*.json')
# VI: Kiểm tra điều kiện bắt buộc; báo lỗi và dừng nếu không thỏa.
if ($jsonFiles.Count -ne 8) { throw "Expected 8 JSON files; found $($jsonFiles.Count)" }
# VI: Thông báo kết quả giải nén và bước xử lý tiếp theo.
Write-Output "Extracted 8 JSON files; execute Python prepare_atrdf.py next."
