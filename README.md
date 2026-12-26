# NCKH Server

Dịch vụ FastAPI cung cấp hai bước suy luận cho pipeline tóm tắt video của [NCKH Tools](https://github.com/nguyenquangpen/NCKH_tools). Florence-2 tạo mô tả chi tiết từ ảnh đại diện của từng cảnh. Llama-2 chuyển prompt của từng cảnh thành hai vector embedding để phía client chấm điểm và chọn cảnh.

## Cài đặt và chạy

Chuẩn bị PyTorch phù hợp với môi trường chạy. Dùng GPU có đủ bộ nhớ và bản `bitsandbytes` tương thích cho cấu hình Llama lượng tử hóa 4 bit. Tài khoản Hugging Face cần được cấp quyền đọc `meta-llama/Llama-2-13b-chat-hf` nếu server phải tải mô hình.

Chạy từ thư mục gốc để Llama đọc được `prompt_config.md`.

```sh
python -m pip install -r requirement.txt
python -m pip install fastapi "uvicorn[standard]" pillow numpy
hf auth login
python ws_routers.py
```

Server lắng nghe cổng `8000`. Client chạy trên cùng máy kết nối tới `ws://127.0.0.1:8000/ws/agent`.

## Giao thức WebSocket

| Bước | Client gửi | Phản hồi thành công |
| --- | --- | --- |
| Nạp Florence | Chuỗi `init_florence` | Chuỗi `ready_florence` |
| Tạo mô tả | JSON có `status: run_florence`, `shot_id` và `image_b64` | JSON có `status: completed`, `shot_id` và `caption` |
| Giải phóng Florence | Chuỗi `success_florence` | JSON có `status: unloaded_florence` |
| Nạp Llama và khởi tạo prefix | Chuỗi `init_llama` | Chuỗi `ready_llama` |
| Trích xuất embedding | JSON có `status: run_llama` và `segment_data` chứa trường `prompt` | JSON có `status: completed_llama` và hai mảng `x1`, `x2` |
| Giải phóng mô hình Llama | Chuỗi `success_llama` | JSON có `status: unloaded_llama` |

`Florence/view.py` dùng `microsoft/Florence-2-large` với tác vụ `<MORE_DETAILED_CAPTION>`. `Llama/view.py` lấy `x1` bằng trung bình tối đa 300 token cuối và `x2` bằng vector của token cuối, cùng từ lớp ẩn áp chót.
