# Ai-Fall · Phát hiện té ngã với camera IP EZVIZ

GitHub Pages phục vụ giao diện tĩnh. Laptop lấy video RTSP, chạy YOLO11n Pose và
ByteTrack, rồi gửi khung hình JPEG có chú thích cho trình duyệt trên chính laptop.
Video và thông tin đăng nhập camera được xử lý trên laptop. Bản này hỗ trợ một camera.
Còi trình duyệt phát khi trang đang kết nối và người dùng đã bấm **Bật còi**.

## 1. Chạy thử trên Windows

Giải nén dự án, mở PowerShell tại thư mục có `app.py`. Dùng Python 3.11 hoặc 3.12.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:CAMERA_SOURCE = "demo"
.\.venv\Scripts\python.exe app.py
```

Mở http://127.0.0.1:8765/ bằng Chrome hoặc Edge, bấm **Kết nối** và
**Bật còi**. Hình mô phỏng phát một sự kiện mỗi 12 giây, sự kiện đầu sau khoảng
9 giây kể từ khi backend khởi động. Sự kiện đã xảy ra trước khi kết nối sẽ hiện trong
lịch sử. Dừng dịch vụ bằng Ctrl+C rồi chạy `Remove-Item Env:CAMERA_SOURCE`
để cấu hình camera trong bước sau có hiệu lực.

## 2. Kết nối camera EZVIZ

1. Tìm model và IP LAN của camera trong ứng dụng EZVIZ hoặc danh sách DHCP của
   router. Laptop cần truy cập được IP camera. Kiểm tra hỗ trợ và bật RTSP theo
   hướng dẫn của đúng model. LAN Live View và RTSP là hai khả năng riêng.
2. Thử URL RTSP trong VLC qua **Media → Open Network Stream**. Một dạng URL tham
   khảo là `rtsp://admin:DEVICE_PASSWORD@192.168.1.50:554/h264/ch1/sub/av_stream`.
   Cổng, tài khoản, mật khẩu và đường dẫn phụ thuộc model và firmware. Một số model
   dùng mã xác minh thiết bị. Nếu substream không mở, kiểm tra đường dẫn main stream
   theo tài liệu model. Mã hóa ký tự đặc biệt trong mật khẩu, ví dụ `@` thành `%40`.
3. Chạy `Copy-Item .env.example .env` rồi điền URL VLC đã kiểm tra vào
   `CAMERA_SOURCE`. Giữ `DEVICE=cpu` cho lần đầu. Khi PyTorch CUDA đã hoạt
   động, có thể thử `DEVICE=0` để dùng GPU NVIDIA.
4. Chạy lại `.\.venv\Scripts\python.exe app.py` và mở giao diện. Lần đầu YOLO
   cần tải `yolo11n-pose.pt` và có thể cài thêm phụ thuộc cho ByteTrack. Nếu mạng
   hạn chế, chuẩn bị trọng số từ Ultralytics và đặt tệp trong thư mục dự án.
   Có thể chọn `CAMERA_SOURCE=0` để thử webcam trước.

## 3. Đưa giao diện lên GitHub Pages

1. Tạo repository GitHub, đưa các tệp dự án lên nhánh `main`, giữ nguyên cấu trúc
   `docs/`. Với thao tác tải qua web, chỉ chọn tệp mẫu, mã nguồn và `docs/`.
   Giữ `.env`, video, thông tin xác thực và trọng số riêng trên laptop.
2. Mở **Settings → Pages → Deploy from a branch**, chọn **main** và **/docs**,
   rồi **Save**. Địa chỉ mặc định có dạng
   `https://TEN_TAI_KHOAN.github.io/TEN_REPO/`.
3. Trong `.env` đặt `PAGES_ORIGIN=https://TEN_TAI_KHOAN.github.io` (bỏ phần
   đường dẫn repo). Tạo mã riêng bằng
   `.\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(32))"`
   và lưu kết quả vào `APP_TOKEN`. Khởi động lại dịch vụ.
4. Trên chính laptop, mở trang Pages qua HTTPS, nhập mã, bấm **Kết nối** và cho
   phép truy cập mạng cục bộ hoặc loopback nếu trình duyệt hỏi. Nếu trình duyệt
   hoặc chính sách máy chặn truy cập, sử dụng giao diện tại http://127.0.0.1:8765/.

Backend chỉ lắng nghe trên loopback. Người mở URL Pages trên máy khác chỉ nhận
giao diện tĩnh. Nút **Ngắt giao diện** dừng xem và phát còi trong tab. Dùng Ctrl+C
ở PowerShell để dừng camera và mô hình.

## Cách phát hiện và hiệu chỉnh

Mỗi ID theo dõi phải có tư thế đứng gần đây, chuyển sang tư thế thân gần ngang
trong 2,5 giây và giữ tư thế đó ít nhất 1 giây. Luật dùng góc vai–hông và tỷ lệ hộp
người. Theo dõi nhiều người hoạt động trong cùng một khung hình. Góc đặt camera,
che khuất, đổi ID, tốc độ xử lý và nằm chủ động có thể ảnh hưởng kết quả.
Hiệu chỉnh các ngưỡng trong `FallTrack.update` bằng video thực tế của vị trí lắp.
Lịch sử 20 sự kiện gần nhất nằm trong RAM và mất khi dừng dịch vụ.

- **VLC không có hình:** kiểm tra IP/cổng, RTSP của model, thông tin xác thực và cùng mạng.
- **VLC có hình, app báo lỗi suy luận:** thử `DEVICE=cpu`, kiểm tra trọng số và
  môi trường nhận diện. 
- **Trang Pages không kết nối:** thử bản local trước, rồi kiểm tra mã, origin,
  và quyền mạng cục bộ/loopback của trình duyệt.
- **Hình cập nhật chậm:** thử substream, ánh sáng phù hợp và GPU. Giao diện lấy
  ảnh mới tối đa khoảng 8 lần mỗi giây, còn tốc độ nhận diện phụ thuộc laptop.
