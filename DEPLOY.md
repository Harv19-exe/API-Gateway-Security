# API Gateway Security — demo online không mật khẩu

Demo công khai dành cho giảng viên, truy cập HTTPS trực tiếp. Repository source có thể tiếp tục Private. Dockerfile, launcher Windows, model, trọng số, source nghiên cứu và giao diện local không đổi. Cloud adapter chỉ hiển thị giao diện được giới hạn riêng cho demo.

## Render
- Đăng nhập https://dashboard.render.com/ bằng GitHub. New > Blueprint > Harv19-exe/API-Gateway-Security, branch main, render.yaml.
- Blueprint Name: API-Gateway-Security. Cấu hình web service Docker, Free, /healthz. Không còn DEMO_PASSWORD. Kiểm tra chỉ có tài nguyên miễn phí trước khi deploy.
- Mở URL HTTPS do Render cấp sau khi Live. Không cần username/mật khẩu.
- Nếu đang mở trang Blueprint cũ, tải lại hoặc vào New > Blueprint lại để lấy commit mới. Nếu đã tạo dịch vụ, kiểm tra sự đồng bộ Blueprint và deploy commit mới nhất.

## Phạm vi public
- Dashboard, Security Events, ML, CUSUM, danh mục giả lập. Hai mẫu GET cố định: /products và /novel-local-path. Model thật chạy Lab Block; CUSUM chỉ cảnh báo.
- Khi startup, chạy 2 mẫu thật (1 ALLOW và 1 BLOCK được xác nhận); log và số liệu là kết quả thực, không phải metric mô phỏng hoặc benchmark nghiên cứu.
- Chặn mọi phương thức ghi, đổi mode, request tùy ý, query ngoài bộ lọc nhật ký. Không truyền credential, header tùy ý hoặc IP người dùng vào model. SQLite demo dùng thư mục tạm mới mỗi lần server khởi động, không dùng dữ liệu nghiệp vụ thật.
- Giới hạn chung 12 request mẫu/phút, tối đa 2.000 request mẫu mỗi tiến trình, và 240 request đọc/phút; có thể bị người khác dùng hết quota. Không phải biện pháp chống DoS production. Tắt dịch vụ khi kết thúc review.
- Bản chạy Windows vẫn có Monitor, Lab Block, CRUD và input tùy chỉnh như trước.
- Free service có thể ngủ khi không có truy cập; thời gian khởi động lại tùy hosting. SQLite demo và CUSUM reset khi restart. Chưa xác minh build Docker, HTTPS Render hoặc trình duyệt thật. Không dùng dữ liệu thật hoặc xem là deployment production.
