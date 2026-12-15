# API Gateway Security — demo online có xác thực

Source local chính thức giữ nguyên. Bổ sung cloud_demo.py (adapter), Dockerfile và render.yaml. Không đổi model, policy, UI, thuật toán hay launcher Windows. Không dùng dữ liệu khách hàng. Cấu hình cloud chỉ nạp profile business-lab, dữ liệu SQLite mới riêng biệt, một worker. Đây là bản demo có giới hạn, không phải production.

## GitHub
1. Tạo repository **Private**, tên `API-Gateway-Security`, tại https://github.com/new (không initialize README/gitignore/license). Không công khai dữ liệu nghiên cứu hoặc trọng số nếu chưa có quyền phân phối.
2. Giải nén ZIP này. Mở CMD trong thư mục API_Gateway_Security. Chạy từng lệnh:

```cmd
git init
git add .
git commit -m "Prepare API Gateway Security demo"
git branch -M main
git remote add origin https://github.com/Harv19-exe/API-Gateway-Security.git
git push -u origin main
```

Đăng nhập GitHub qua Git Credential Manager nếu được hỏi; không dán token/mật khẩu vào chat hay commit. Nếu repo đã tồn tại, không force push; kiểm tra nội dung/remote trước.

## Render
1. Đăng nhập https://dashboard.render.com/ và kết nối GitHub, cho phép repository trên.
2. New > Blueprint > chọn repo; Render đọc render.yaml. Chọn Free, kiểm tra không có tài nguyên tính phí.
3. Điền DEMO_PASSWORD bằng mật khẩu ngẫu nhiên riêng, ASCII tối thiểu 24 ký tự. Không lưu vào repo. Render tự cung cấp RENDER_EXTERNAL_HOSTNAME. Chỉ dùng HTTPS và domain onrender.com; không dùng custom domain với adapter này.
4. Sau deploy, mở URL HTTPS được Render cấp. Trình duyệt hỏi username `lecturer`, password là giá trị đã nhập. Không gửi mật khẩu trong URL.
5. Kiểm tra từ cửa sổ ẩn danh: trang chính phải yêu cầu đăng nhập; /api/status và /gateway/products cũng phải yêu cầu đăng nhập. Sau đăng nhập, Dashboard, Monitor, ALLOW, Lab Block, BLOCK, CUSUM, CRUD và Security Events phải hoạt động. Gửi URL và mật khẩu riêng cho GVHD. Khi kết thúc review, đổi mật khẩu hoặc tắt dịch vụ.

Free service có thể ngủ sau 15 phút, cold start, giới hạn RAM; SQLite bị mất dữ liệu khi restart/redeploy. Không dùng cho production. Chưa xác minh build trên Render; phụ thuộc Linux đúng phiên bản cần được cài và kiểm tra tại hosting. HTTPS do Render cung cấp, không mở container trực tiếp ra Internet.

Clean: bỏ CSV ATRDF đã xử lý và hai model joblib baseline lịch sử (không dùng khi serving); giữ source nghiên cứu, trọng số NPZ, metrics. Các bài nghiên cứu cần dữ liệu/baseline đã bỏ không chạy đầy đủ ngay từ gói cloud. Bản ZIP gốc giữ nguyên để tái lập.
