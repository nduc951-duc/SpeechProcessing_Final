# VoiceCheck — ứng dụng điểm danh bằng giọng nói

Ứng dụng Gradio sử dụng checkpoint `best_voice_attendance_model.pth` để nhận diện người nói và lưu kết quả điểm danh vào `attendance.csv`.

## Yêu cầu

- Windows 10 hoặc Windows 11.
- Python 3.10 trở lên.
- Các file model và cấu hình phải nằm cùng thư mục với `app.py`.

## Cài đặt lần đầu

Mở PowerShell tại thư mục dự án và chạy:

```powershell
py -3 -m pip install -r requirements.txt
```

Máy này sử dụng Python Launcher nên cần dùng `py -3`. Nếu chạy `python app.py`, Windows có thể báo không tìm thấy Python.

## Chạy ứng dụng

```powershell
py -3 app.py
```

Sau khi thấy server khởi động, mở trình duyệt tại:

```text
http://127.0.0.1:7860
```

Nếu trình duyệt chưa cập nhật giao diện mới, nhấn `Ctrl + F5`.

## Sử dụng

1. Mở tab **Điểm danh**.
2. Cho phép trình duyệt sử dụng microphone.
3. Ghi âm rõ ràng khoảng 2–4 giây hoặc tải một file audio.
4. Nghe lại bản ghi để kiểm tra.
5. Nhấn **Nhận diện & điểm danh**.
6. Xem danh sách bên dưới hoặc nhấn **Tải file CSV**.

Tab **Danh sách người nói** hiển thị ánh xạ giữa mã VCTK và sinh viên giả lập. Ví dụ `p226` tương ứng `Student 001`, còn `p255` tương ứng `Student 020`.

## Tắt ứng dụng

Quay lại cửa sổ PowerShell đang chạy app và nhấn:

```text
Ctrl + C
```

## Xử lý lỗi thường gặp

### Windows báo không tìm thấy Python

Dùng:

```powershell
py -3 app.py
```

thay cho `python app.py`.

### Không ghi âm được

- Cho phép microphone trong trình duyệt và Windows Settings.
- Tải lại trang bằng `Ctrl + F5`.
- Kiểm tra đúng microphone trong cài đặt âm thanh của Windows.
- Có thể dùng chức năng tải file audio để demo dự phòng.

### Cổng 7860 đang được sử dụng

Tắt cửa sổ app cũ bằng `Ctrl + C`, sau đó chạy lại `py -3 app.py`.

## Lưu ý về mô hình

- Audio được xử lý ở 16 kHz với MFCC, delta và delta².
- Ngưỡng nhận diện người lạ mặc định là `0.75`; đây là ngưỡng phục vụ demo.
- `speaker_info.json` đang chứa tên giả lập `Student 001` đến `Student 080`. Có thể thay thông tin hiển thị mà không cần train lại model.
