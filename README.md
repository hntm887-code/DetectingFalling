# DetectingFalling

Ứng dụng Python phát hiện té ngã từ webcam hoặc video MP4 và phát âm báo trên Windows. Ứng dụng dùng YOLO11n-Pose để ước lượng tư thế và ByteTrack để theo dõi từng người.

Luồng phát hiện gồm ba trạng thái **Bình thường → Nghi ngờ té ngã → Xác nhận té ngã**. Khi xác nhận một sự kiện, ứng dụng phát âm báo và ghi thời điểm cùng mã theo dõi vào `falls.csv`.

## Cài đặt trên Windows

Cài Git và Python 3.11, sau đó mở PowerShell và chạy:

```powershell
git clone https://github.com/hntm887-code/DetectingFalling.git
cd DetectingFalling
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Chạy với video MP4

Đặt tệp `demo.mp4` vào thư mục `DetectingFalling`:

```powershell
.\.venv\Scripts\python.exe app.py --source ".\demo.mp4"
```

## Chạy với webcam

```powershell
.\.venv\Scripts\python.exe app.py --source 0
```

Để dùng âm còi riêng, đặt tệp `alarm.wav` vào thư mục dự án và chạy:

```powershell
.\.venv\Scripts\python.exe app.py --source 0 --wav ".\alarm.wav"
```

Khi bỏ `--wav`, ứng dụng dùng âm báo hệ thống Windows. Nhấn **Q** trong cửa sổ video để thoát.
