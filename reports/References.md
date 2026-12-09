# Danh Sách Nguồn Trích Dẫn (References)

Toàn bộ URL, phiên bản commit, giấy phép và mã băm SHA-256 dưới đây được kiểm tra và xác thực trực tiếp trong quá trình thực hiện (`2026-12-08` – `2026-12-09`).

---

## 1. Dữ Liệu Huấn Luyện & Video Đánh Giá


- **Bộ dữ liệu Fire & Smoke đã xử lý sạch không rò rỉ (Google Drive — `train`/`val`/`test`):** https://drive.google.com/drive/u/0/folders/15QZNhozZ9G7zw8_CYWXShTeyDvOMzE3z  
  *Ngày truy cập / công bố:* `2026-12-09` | *Quy mô:* `9,028` Train / `1,488` Val / `1,463` Frozen Test (`~4.30 GiB`), xác thực `0` rò rỉ theo nhóm video, `SHA-256` và `dHash <= 3`.
- **Bộ 7 video kiểm thử thực tế của đề bài (`Video_AI/a1_fire/`):** `factory1.mp4`, `factory2.mp4`, `factory3.mp4` (H.264 `1920×1080`, `24 fps`) và `phone1.mp4`, `phone2.mp4`, `phone3.mp4`, `phone4.mp4` (HEVC `1080×1920`, `30 fps`); tổng `9,239` khung hình / `314.24 giây`. *Ngày kiểm định GT (`data/ground_truth/video_events.csv`):* `2026-12-09`.

---

## 2. Mô Hình Tiền Huấn Luyện Đã Xác Thực (2 Lớp `fire` + `smoke`)

- **Ứng viên 1 (`E01` — YOLOv8n Fire/Smoke):** https://huggingface.co/rabahdev/fire-smoke-yolov8n  
  *Ngày truy cập:* `2026-12-08` | *Checkpoint:* `best.pt` (`5.941 MB`, `3,011,238` tham số) | *Revision:* `13017fe8af477c25f5298d168e2dfede4b000753` | *SHA-256:* `b91633799ceb052c814b4f8b77a37efc9a40f002d528df97d74463585fa4f28f` | *Giấy phép:* `agpl-3.0` | *Dữ liệu huấn luyện công bố:* D-Fire (`14,122` train / `3,099` val / `4,306` test, `640×640`) | *Ánh xạ lớp:* `{0: smoke, 1: fire}` → `{0: fire, 1: smoke}`.
- **Ứng viên 2 (`E02` — YOLO11s Fire/Smoke, mô hình Baseline được chọn):** https://huggingface.co/leeyunjai/yolo11-firedetect  
  *Ngày truy cập:* `2026-12-08` | *Checkpoint:* `firedetect-11s.pt` (`18.332 MB`, `9,428,566` tham số) | *Revision:* `090608b499d19a6e732f9420cfe1d30b37c6ce38` | *SHA-256:* `3009bc8cdc81d879ca3e48ca8c37f6cb9bffa505a3ef474247a73a38fa81d0bf` | *Giấy phép:* Không nêu rõ trong model card (kế thừa kiến trúc Ultralytics YOLO11) | *Ánh xạ lớp:* `{0: Fire, 1: Smoke}` → `{0: fire, 1: smoke}`.

---

## 3. Framework & Thư Viện Phần Mềm (Phiên Bản Thực Tế Trong `.venv`)

- **Ultralytics YOLO (`8.4.117`):** https://docs.ultralytics.com/  
  *Ngày truy cập:* `2026-12-08` | *Giấy phép:* AGPL-3.0 / Enterprise.
- **PyTorch (`2.14.1+cu126`) & Torchvision (`0.29.1+cu126`):** https://pytorch.org/docs/stable/  
  *Ngày truy cập:* `2026-12-08` | *Giấy phép:* BSD-3-Clause.
- **Hugging Face Hub (`2.6.0`):** https://huggingface.co/docs/huggingface_hub/  
  *Ngày truy cập:* `2026-12-08` | *Giấy phép:* Apache-2.0.
- **OpenCV (`5.0.0`):** https://docs.opencv.org/  
  *Ngày truy cập:* `2026-12-08` | *Giấy phép:* Apache-2.0.
- **NumPy (`2.5.4`) & Pandas (`3.1.2`):** https://numpy.org/doc/ · https://pandas.pydata.org/docs/  
  *Ngày truy cập:* `2026-12-08` | *Giấy phép:* BSD-3-Clause.
- **Matplotlib (`3.11.2`) & Pillow (`13.0.0`):** https://matplotlib.org/stable/ · https://pillow.readthedocs.io/  
  *Ngày truy cập:* `2026-12-08` | *Giấy phép:* PSF / MIT-CMU.
- **NVIDIA Management Library (`nvidia-ml-py 13.615.71`):** https://pypi.org/project/nvidia-ml-py/  
  *Ngày truy cập:* `2026-12-08` | *Giấy phép:* BSD-3-Clause.
- **psutil (`7.2.2`):** https://psutil.readthedocs.io/  
  *Ngày truy cập:* `2026-12-08` | *Giấy phép:* BSD-3-Clause.
- **pytest (`9.2.0`):** https://docs.pytest.org/  
  *Ngày truy cập:* `2026-12-08` | *Giấy phép:* MIT.

---

## 4. Phương Pháp Đánh Giá & Thông Số Phần Cứng Tham Chiếu

- **COCO Object Detection Evaluation (ngưỡng kích thước `small < 32²`, `medium < 96²`, `large >= 96² px²`; nội suy AP 101 điểm):** https://cocodataset.org/#detection-eval  
  *Ngày truy cập:* `2026-12-08`.
- **Thông số kiến trúc NVIDIA GeForce RTX 30 Series (RTX 3060 12 GB vs RTX 3080 Ti 12 GB — căn cứ ước tính phân tích Mục 6.2):** https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/compare/  
  *Ngày truy cập:* `2026-12-09` (so sánh CUDA cores `3,584` vs `10,240` và băng thông bộ nhớ `360 GB/s` vs `912 GB/s`).
- **Thông số CPU Intel Core thế hệ 10 & thế hệ 12 (`i5-10400F` vs `i9-12900K/12900` — căn cứ ước tính giải mã JPEG/video CPU Mục 6.2):** https://ark.intel.com/  
  *Ngày truy cập:* `2026-12-09`.
