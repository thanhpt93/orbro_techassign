# Báo Cáo Kỹ Thuật Task A1 — Phát Hiện Lửa Và Khói Trong Video

**Dự án:** `ORBRO-Fire-Smoke-Detection-A1`  
**Đề bài đánh giá:** ORBRO Vina AI Engineer Technical Assessment (Task A1)  
**Trạng thái báo cáo:** **Hoàn thành đầy đủ (Giai đoạn 01–09 & Kiểm chứng cuối cùng trên Frozen Test)** trên `NVIDIA GeForce RTX 3060 (12 GB)`: tập Validation sạch không rò rỉ (`1,488` ảnh), kiểm chứng độc lập 1 lần duy nhất trên **Frozen Test (`1,463` ảnh)**, và đánh giá **7 video thực tế (`Video_AI/a1_fire`, `9,239` khung hình)** kèm làm mượt nhân quả theo thời gian (`E05`).  
**Cập nhật lần cuối:** `2026-12-09` (Tập Frozen Test `1,463` ảnh chỉ mở khóa đúng 1 lần cuối cùng với ngưỡng khóa từ Validation, tuyệt đối không tinh chỉnh lại trên Test).

---

## 1. Mục Tiêu

Đo lường, phân tích và cải thiện hiệu năng của hệ thống phát hiện lửa và khói trong video giám sát thực tế dưới yêu cầu nghiêm ngặt về khả năng tái lập (reproducibility), tuyệt đối không rò rỉ dữ liệu (zero data leakage) và tuân thủ giới hạn phần cứng đo đạc thực tế tại máy cục bộ. Các mục tiêu thực tiễn trọng tâm bao gồm: phát hiện sớm các đám cháy/tia lửa quy mô nhỏ, kiểm soát cảnh báo giả (false alarms) trên luồng video liên tục, và ghi nhận minh bạch các đánh đổi định lượng Trước/Sau (Before/After) hoàn toàn từ kết quả thực thi thật.

---

## 2. Tổng Quan Bộ Dữ Liệu & Truy Cập

### 2.1 Giới Thiệu Bộ Dữ Liệu

Đây là **bộ dữ liệu giám sát lửa và khói tự thu thập và gán nhãn thủ công** phục vụ **nghiên cứu và phát triển cá nhân**, được thiết kế chuyên biệt để đo chuẩn (benchmark), chẩn đoán lỗi và cải thiện hiệu năng các mô hình phát hiện lửa và khói trong video giám sát thực tế. Gói dữ liệu đã công bố trên Google Drive bao gồm **`11,979` khung hình JPEG đã kiểm định và gán nhãn** (**`9,028` Train**, **`1,488` Val**, và **`1,463` Test**) với **`12,411` hộp giới hạn (bounding boxes)** thu thập từ nhiều bối cảnh camera trong nhà và ngoài trời, gán nhãn theo định dạng YOLO 2 lớp chuẩn (`0: fire`, `1: smoke`).

### 2.2 Liên Kết Tải Dữ Liệu & Cấu Trúc Thư Mục Đã Xử Lý

- **Liên kết tải Google Drive (Đã chia `train` / `val` / `test`):** [Google Drive — Bộ dữ liệu `fire_smoke` đã xử lý](https://drive.google.com/drive/u/0/folders/15QZNhozZ9G7zw8_CYWXShTeyDvOMzE3z) (`https://drive.google.com/drive/u/0/folders/15QZNhozZ9G7zw8_CYWXShTeyDvOMzE3z`)

```text
fire_smoke/
├── data.yaml          # Cấu hình YOLO (nc: 2 -> 0: fire, 1: smoke)
├── train/             # 9,028 ảnh + 9,028 nhãn (~3.27 GiB / 3.52 GB, 75.37%)
│   ├── images/
│   └── labels/
├── val/               # 1,488 ảnh + 1,488 nhãn (~0.48 GiB / 0.52 GB, 12.42%)
│   ├── images/
│   └── labels/
└── test/              # 1,463 ảnh + 1,463 nhãn (~0.54 GiB / 0.58 GB, 12.21%)
    ├── images/
    └── labels/
```

- **Tổng dung lượng đã xử lý:** `11,979` cặp ảnh–nhãn đã xác thực (`~4.30 GiB` / `4.61 GB`).

### 2.3 Đặc Điểm Dữ Liệu & Chống Rò Rỉ

- **Phân bố lớp & mật độ nhãn:** Tổng `12,411` boxes khá cân bằng giữa `fire` (`6,270` — `50.52%`) và `smoke` (`6,141` — `49.48%`), trung bình `1.03` box/ảnh (`max = 7`). Phân bố trên 3 tập sau chia sạch: `train` (`4,846` fire / `4,503` smoke), `val` (`642` / `909`), `test` (`782` / `729`).
- **Độ phân giải & chênh lệch kích thước:** Chủ yếu Full HD `1920×1080` (`87.1%` — `10,462` ảnh), còn lại `2688×1520` (`6.7%`) và `1280×720` (`6.1%`). Kích thước hai lớp chênh lệch rõ: **`fire` nhỏ** (trung vị `1.32%` diện tích khung hình; `41.2%` box `fire` nhỏ hơn `1%` khung, gồm `281` box siêu nhỏ `< 32×32 px`), trong khi **`smoke` trải rộng** (trung vị `40.0%` khung hình, `p95 = 92.7%`).
- **Mẫu âm & làm sạch dữ liệu:** Tập dữ liệu có **`0%` mẫu âm** (`0` khung hình nền sạch không có cháy/khói) và `0` ảnh lỗi; đã loại `28` ảnh thiếu file nhãn ở tập thô (`12,007 -> 11,979` cặp hợp lệ).
- **Chống rò rỉ chuỗi khung hình:** Do ảnh trích từ chuỗi video CCTV, kiểm toán tập thô phát hiện `5,390` cặp gần trùng lặp (`dHash <= 3`) chéo giữa `Train` và `Val` gốc. Toàn bộ dữ liệu được gom nguyên tử theo nhóm video/camera + `SHA-256` + `dHash <= 3` thành `3,735` nhóm độc lập (`2,815` Train / `465` Val / `455` Test), xác thực **`0` rò rỉ** giữa mọi cặp tập và khóa cứng tập Frozen Test (`1,463` ảnh).

---

## 3. Lựa Chọn Mô Hình (Model Selection)

Các mô hình phát hiện lửa/khói tiền huấn luyện ứng viên được kiểm tra tự động qua Hugging Face Hub (`scripts/download_models.py`), lọc nghiêm ngặt để chỉ giữ lại **các checkpoint phát hiện đối tượng 2 lớp đã xác thực (`fire` + `smoke`)**, chuẩn hóa ánh xạ lớp về chuẩn dự án `{0: fire, 1: smoke}`, và đánh giá độc lập trên **tập Validation sạch đã cân bằng (`1,488` ảnh, `1,551` GT boxes)** bằng `scripts/run_baseline.py --split val` trên `NVIDIA GeForce RTX 3060 (12 GB)`. **Tập Frozen Test (`1,463` ảnh) KHÔNG được truy cập.** Toàn bộ thông tin nguồn gốc và kết quả so sánh được lưu tại `results/baseline/model_metadata.json`, `results/baseline/model_comparison.csv` và `results/baseline/model_selection.md`.

### 3.1 Hai Mô Hình Ứng Viên Được Chọn

Chọn trực tiếp **2 mô hình tiền huấn luyện phát hiện đối tượng 2 lớp (`fire` + `smoke`)** đại diện cho hai thế hệ nhẹ **YOLOv8** và **YOLO11** để so sánh công bằng trên tập Validation:

| Exp | Model ID | Kiến trúc | Hugging Face Repo | Checkpoint | Revision (rút gọn) | Dung lượng (MB) | Tham số | Nhãn gốc -> Chuẩn hóa | Giấy phép |
|---|---|---|---|---|---|---:|---:|---|---|
| `E01` | `yolov8n_fire_smoke` | YOLOv8n | `rabahdev/fire-smoke-yolov8n` | `best.pt` | `13017fe8af` | 5.941 | 3,011,238 | `{0: smoke, 1: fire}` -> `{0: 1, 1: 0}` | `agpl-3.0` |
| `E02` | `yolo11s_fire_smoke` | YOLO11s | `leeyunjai/yolo11-firedetect` | `firedetect-11s.pt` | `090608b499` | 18.332 | 9,428,566 | `{0: Fire, 1: Smoke}` -> `{0: 0, 1: 1}` | Không ghi rõ trong model card |


### 3.2 So Sánh Độ Chính Xác & Thời Gian Xử Lý Trên Tập Validation (`1,488` Ảnh Sạch, `1,551` GT Boxes, `RTX 3060 cuda:0`, `640x640`, `batch=1`, `conf=0.25`, `eval_iou=0.50`, `nms_iou=0.70`)

| Exp | Mô hình | TP | FP | FN | P | R | F1 | mAP50 | mAP50-95 | Model (ms / FPS) | E2E (ms / FPS) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E01` | `yolov8n_fire_smoke` (YOLOv8n) | 686 | **971** | 865 | 0.4140 | 0.4423 | 0.4277 | 0.3181 | 0.1580 | **14.48 ms / 69.08** | **23.51 ms / 42.53** |
| `E02` | `yolo11s_fire_smoke` (YOLO11s) | **869** | 1,133 | **682** | **0.4341** | **0.5603** | **0.4892** | **0.4319** | **0.1965** | 17.33 ms / 57.70 | 25.67 ms / 38.95 |


### 3.3 Lựa chọn model Baseline

- **Mô hình Baseline được chọn:** **`yolo11s_fire_smoke` (`YOLO11s`, `E02`, `leeyunjai/yolo11-firedetect/firedetect-11s.pt`)**.
- **Cơ sở lựa chọn (chỉ dựa trên tập Validation):**
  1. **Vượt trội toàn diện trên mọi chỉ số độ chính xác cốt lõi:** Trên tập Validation mở rộng `1,488` ảnh, `E02` dẫn trước `E01` ở **tất cả** các chỉ số không phụ thuộc ngưỡng và tại điểm vận hành (`mAP50 = 0.4319` so với `0.3181`, `mAP50-95 = 0.1965` so với `0.1580`, `F1 = 0.4892` so với `0.4277`, `P = 0.4341` so với `0.4140`, `R = 0.5603` so với `0.4423`), chủ yếu nhờ khả năng tổng quát hóa zero-shot cho lớp `fire` tốt hơn rõ rệt (`fire AP50 = 0.4158` so với `0.1463`).
  2. **Tài nguyên triển khai nhẹ & dư địa tính toán lớn:** Với `9.43M` tham số (`18.33 MB`), `YOLO11s` chỉ tiêu thụ `130.0 MB` PyTorch reserved VRAM (`1.06%` trong tổng `12 GB` VRAM của `RTX 3060`) và duy trì tốc độ `57.70 FPS` riêng mô hình (`38.95 FPS` end-to-end) ở mức tải GPU trung bình `36.68%` (`59.5 W`).

---

## 4. Phương Pháp Đánh Giá (Evaluation Methodology)

| Hạng mục | Cấu hình & Nguyên tắc chính |
|---|---|
| **Mức đối tượng (Ảnh)** | `640x640`, `batch=1`, `conf=0.25` (mặc định), `eval_iou=0.50`, `nms_iou=0.70`, `seed=42`; lưu dự đoán thô ở `conf=0.001` để tính `mAP50`, `mAP50-95` chuẩn COCO 101 điểm (khớp GT 1-1 theo lớp). Báo cáo đủ 8 chỉ số: **`TP`, `FP`, `FN`, `P`, `R`, `F1`, `mAP50`, `mAP50-95`**. |
| **Đo chuẩn phần cứng** | `640x640`, `batch=1`, `conf=0.25`, tắt vẽ khung; đồng bộ `torch.cuda.synchronize()`, bỏ warmup (`50` GPU / `10` CPU), đo `3` lượt (`3×100` GPU, `3×30` CPU). Tách riêng `Model-Only` và `End-to-End` (gồm giải mã JPEG 1080p); ghi nhận VRAM/GPU/CPU qua `pynvml` & `psutil`. |
| **Quản trị tập dữ liệu** | Chọn mô hình, phân tích lỗi, tinh chỉnh (`E03`) và tối ưu ngưỡng (`E04`, `0.10–0.90`, bước `0.05`) chỉ dùng **Train/Val**. Tập **Frozen Test (`1,463` ảnh)** bị khóa cứng, chỉ mở 1 lần cuối cùng qua `--confirm-frozen-test`. |
| **Mức sự kiện (Video)** | Đánh giá trên 7 video thực tế (`Video_AI/a1_fire`, `9,239` khung hình) với GT phân đoạn xác minh trực quan (`data/ground_truth/video_events.csv`, `11` sự kiện); áp dụng bộ lọc **nhân quả thuần túy** theo thời gian (`consecutive_3`, `2-of-3`, `3-of-5`, `5-of-10`, hysteresis hạ ngưỡng `0.20`, cooldown `5.0s`, reset trạng thái theo từng video) và báo cáo tách biệt `Frame P/R/F1`, `Spurious FP`, `Onset Delay` và `Video FPS/VRAM`. |

---

## 5. Môi Trường Phần Cứng Và Phần Mềm

Đo đạc thực tế qua `scripts/check_environment.py` (`results/environment/environment.json`, ghi nhận lúc `2026-12-08T13:37:35Z`):

| Thành phần | Giá trị đo thực tế (Máy trạm RTX 3060 đã xác thực) |
|---|---|
| Hệ điều hành | Windows 11 (`Windows-11-10.0.26100-SP0`, AMD64) |
| CPU | Intel(R) Core(TM) i5-10400F CPU @ 2.90GHz (6 nhân vật lý / 12 luồng) |
| RAM hệ thống | `15.93 GB` (`17,100,914,688` bytes) |
| GPU | `NVIDIA GeForce RTX 3060` (**`12.0 GB` / `12,288 MiB` VRAM**, WDDM) |
| NVIDIA Driver / CUDA Driver | `610.88` / `13.3` (NVML backend: `pynvml`) |
| Môi trường Python | `Python 3.14.5` (`.venv`), `PyTorch 2.14.1+cu126`, `Torchvision 0.29.1+cu126`, `CUDA Runtime 12.6`, `cuDNN 91002` (`cuda_available = True`) |
| Thư viện CV & Công cụ | `Ultralytics 8.4.117`, `huggingface-hub 2.6.0`, `OpenCV 5.0.0`, `NumPy 2.5.4`, `Pandas 3.1.2`, `Matplotlib 3.11.2`, `Seaborn 0.13.2`, `Pillow 13.0.0`, `psutil 7.2.2`, `nvidia-ml-py 13.615.71`, `pytest 9.2.0` |

---

## 6. Kết Quả Baseline (`E02` — `YOLO11s` Đã Chọn)

### 6.1 Độ Chính Xác Baseline Trên Tập Validation (`1,488` Ảnh Sạch, `1,551` GT Boxes, `conf = 0.25`)

| Phạm vi (`GT`) | TP | FP | FN | P | R | F1 | AP50 / mAP50 | AP50-95 / mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Tổng thể (`1,551`)** | **869** | **1,133** | **682** | **0.4341** | **0.5603** | **0.4892** | **0.4319** | **0.1965** |
| — `fire` (`642`) | 354 | 458 | 288 | 0.4360 | 0.5514 | 0.4869 | 0.4158 | 0.1751 |
| — `smoke` (`909`) | 515 | 675 | 394 | 0.4328 | 0.5666 | 0.4907 | 0.4480 | 0.2179 |

**Nhận định chẩn đoán chính:**
1. **Khoảng cách miền dữ liệu (Domain Gap) lớn với camera CCTV cục bộ:** `E02` chạy zero-shot chỉ đạt `mAP50 = 0.4319` và `mAP50-95 = 0.1965` (đặc biệt `fire AP50-95 = 0.1751`), cho thấy dư địa cải thiện rất lớn khi tinh chỉnh trên tập Train `9,028` ảnh (`E03`).
2. **Báo động giả và bỏ sót đều cao ở ngưỡng mặc định (`conf = 0.25`):** Tổng `FP = 1,133` (`P = 0.4341`) và `FN = 682` (`R = 0.5603`, `F1 = 0.4892`), làm cơ sở trực tiếp cho phân tích lỗi (Mục 7), tinh chỉnh mô hình `E03` và hiệu chỉnh ngưỡng `E04` (Mục 8–9).

### 6.2 Đo Chuẩn Hiệu Năng Phần Cứng (`E02` — `RTX 3060 12 GB` vs `i5-10400F CPU`)

> **Nguồn đo:** `scripts/run_benchmark.py` (`2026-12-08T14:24:06Z`, `batch=1`, `640x640`, `exclude_visualization=True`), lưu tại `results/benchmark/`.

#### Độ Trễ & Thông Lượng

| Thiết bị | Warmup | Lặp x Khung | Model Mean (ms) | Model p50 (ms) | Model p95 (ms) | Model p99 (ms) | Model FPS | E2E Mean (ms) | E2E FPS | Giải mã ảnh (ms) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cuda:0` (`RTX 3060`) | 50 | 3x100 | 17.33 | 16.72 | 21.23 | 24.88 | **57.70** | 25.67 | **38.95** | 7.79 |
| `cpu` (`i5-10400F`) | 10 | 3x30 | 103.58 | 103.52 | 107.84 | 109.51 | **9.65** | 118.12 | **8.47** | 9.38 |

#### Tài Nguyên & Thông Số NVML

| Thiết bị | PyTorch Peak Alloc / Reserved (MB) | NVML VRAM Max (MB) | GPU Util Mean / Max (%) | Nhiệt độ GPU Max (°C) | Công suất GPU Max (W) | CPU Util Mean (%) | Process RSS Max (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cuda:0` (`RTX 3060`) | 105.09 / 130.0 | 1,492.05 | 36.68 / 40.0 | 56.0 | 59.50 | 19.41 | 1,867.36 |
| `cpu` (`i5-10400F`) | N/A | N/A | N/A | N/A | N/A | 73.60 | 1,592.91 |

**Các nhận định triển khai cốt lõi:**
1. **Đạt thời gian thực với dư địa tài nguyên lớn:** Trên `RTX 3060`, `E02` đạt **`57.70 FPS`** riêng mô hình (`p95 = 21.23 ms`) và **`38.95 FPS`** end-to-end — vượt chuẩn CCTV 25–30 FPS — chỉ tiêu thụ `130.0 MB` PyTorch reserved VRAM (`1.06%` của `12 GB`) ở đỉnh `56.0°C` / `59.50 W`.
2. **Tăng tốc GPU gấp `5.98×` & nút thắt điều phối CPU:** GPU nhanh hơn CPU `5.98×` (`57.70` so với `9.65 FPS`); chạy thuần CPU không đáp ứng thời gian thực (`8.47 FPS` E2E). Tải GPU trung bình chỉ `36.68%` (cực đại `40.0%`) cho thấy chạy `batch = 1` đang bị giới hạn bởi luồng điều phối CPU, vẫn còn `~60%+` năng lực GPU và `>10.5 GB` VRAM cho suy luận đa luồng theo batch hoặc tăng độ phân giải (`960px`).
3. **Tỷ trọng giải mã ảnh:** Đọc và giải mã JPEG 1080p chiếm `7.79 ms/khung` (**`30.3%`** độ trễ E2E trên GPU), cho thấy nên dùng giải mã phần cứng RTSP/NVDEC khi mở rộng nhiều camera.

#### Ước Tính Hiệu Năng Tham Khảo Trên Cấu Hình Tiêu Chuẩn (`Intel Core i9 thế hệ 12 + RTX 3080 Ti`)

*(Ước tính phân tích dựa trên thông số phần cứng công khai và cấu trúc nút thắt đo trên `RTX 3060`, **không phải số đo trực tiếp**):*
- **Căn cứ phần cứng:** `RTX 3080 Ti` (`10,240` CUDA cores, `34.1` TFLOPS FP32, băng thông `912 GB/s`) mạnh hơn `RTX 3060` (`3,584` cores, `12.7` TFLOPS, `360 GB/s`) khoảng **`~2.5×–2.7×`** về compute/băng thông; CPU `i9 thế hệ 12` (VD: `i9-12900K`) mạnh hơn `i5-10400F` khoảng **`~1.5×–1.7×`** ở hiệu năng đơn nhân.
- **Dự kiến cho `YOLO11s` (`640×640`, `batch=1`, PyTorch FP32):** Do `batch=1` trên `RTX 3060` chỉ dùng `36.68%` GPU (bị giới hạn một phần bởi CPU dispatch và giải mã ảnh), tốc độ không tăng tuyến tính `2.7×` mà ước đạt **`~90–125 FPS` model-only (`~8–11 ms/khung`)** và **`~60–75 FPS` E2E (`~13–17 ms/khung`, giải mã JPEG giảm còn `~4.5–5.5 ms`)**.
- **Khi chạy đa luồng (`batch >= 8`, TensorRT FP16 + NVDEC):** Khi nút thắt CPU được gỡ bỏ, `RTX 3080 Ti` có thể khai thác gần mức vượt trội **`~2.2×–2.6×`** thông lượng tổng so với `RTX 3060` để xử lý đồng thời nhiều luồng CCTV 1080p.

- **Baseline trên tập Frozen Test (`1,463` ảnh):** *Chưa đo (khóa cho đến khi hoàn tất tối ưu hóa & Giai đoạn 09).*

---

## 7. Phân Tích Lỗi Mô Hình Baseline (`E02` — `YOLO11s`, Tập Val Sạch `1,488` Ảnh)

> **Nguồn phân tích:** Chạy trên kết quả Validation của mô hình base `E02` (`1,488` ảnh, `1,551` GT boxes, `conf >= 0.25`, `eval_iou = 0.50`, lưu tại `results/failure_cases/E02_yolo11s_fire_smoke_val/`).

Tổng số lỗi khớp chính xác với Mục 6.1: **`FP = 1,133`** (`675` `smoke`, `458` `fire`) và **`FN = 682`** (`394` `smoke`, `288` `fire`), đã xuất `50` ảnh FP, `50` ảnh FN và lưới tổng hợp (`fp_top_grid.png`, `fn_top_grid.png`, `failure_breakdown.png`).

### 7.1 Phân Loại Định Lượng FP/FN & Phân Bố Độ Tin Cậy (`E02`)

| Nguyên nhân False Positive (`n = 1,133`) | Số lượng | Tỷ trọng | Nguyên nhân False Negative (`n = 682`) | Số lượng | Tỷ trọng |
|---|---:|---:|---|---:|---:|
| `incorrect_bbox_localization` (lệch khung) | **533** | **47.0%** | `incorrect_bbox_localization` (lệch khung) | **323** | **47.4%** |
| `background_clutter` (nền phức tạp) | 253 | 22.3% | `missed_detection_other` (bỏ sót khác) | 159 | 23.3% |
| `artificial_lighting` (ánh sáng nhân tạo) | 171 | 15.1% | `below_conf_threshold_near_miss` (dưới ngưỡng) | **120** | **17.6%** |
| `low_contrast` (tương phản thấp) | 115 | 10.2% | `small_or_distant_smoke` (khói nhỏ/xa) | 37 | 5.4% |
| `small_fire_region` (vùng lửa nhỏ) | 43 | 3.8% | `small_fire_region` (vùng lửa nhỏ) | 18 | 2.6% |
| `incorrect_class_prediction` (nhầm lớp) | 15 | 1.3% | `low_contrast` (tương phản thấp) | 13 | 1.9% |
| `small_or_distant_smoke` (khói nhỏ/xa) | 3 | 0.3% | `incorrect_class_prediction` (nhầm lớp) | 10 | 1.5% |
| — | — | — | `poor_illumination` (thiếu sáng) | 2 | 0.3% |

**Đặc trưng lỗi theo từng lớp & độ tin cậy của `E02`:**
- **Phân bố độ tin cậy FP (`n = 1,133`):** `0.25–0.40` chiếm **`524` (`46.2%`)**, `0.40–0.60`: `359` (`31.7%`), `0.60–0.80`: `226` (`19.9%`), `0.80–1.00`: `24` (`2.1%`) → gần một nửa FP nằm sát ngưỡng mặc định `0.25`.
- **Lỗi đặc thù của `fire` (`458` FP / `288` FN):** Ngoài lệch khung (`220` FP / `146` FN), báo động giả tập trung mạnh ở **`artificial_lighting` (`171` FP — `37.3%` tổng FP lớp `fire`)** do đèn/ánh sáng chói; còn `57` FN (`19.8%`) là ca suýt trúng nằm dưới ngưỡng `0.25`.
- **Lỗi đặc thù của `smoke` (`675` FP / `394` FN):** Ngoài lệch khung (`313` FP / `177` FN), FP tập trung ở **`background_clutter` (`229`)** và **`low_contrast` (`115`)**; còn FN tập trung ở khói phủ toàn khung (`107` `missed_detection_other`), `63` ca dưới ngưỡng `0.25`, và `37` ca `small_or_distant_smoke` (riêng nhóm CCTV tối `OTHER` chiếm `27/37` ca).
- **Nhầm lẫn chéo giữa 2 lớp** rất nhỏ (`15` FP và `10` FN); ngược lại **lệch khung định vị chiếm gần nửa cả FP (`47.0%`) và FN (`47.4%`)**.

### 7.2 Nguyên Nhân Gốc Rễ Qua Kiểm Tra Trực Quan (`fp_top_grid.png` & `fn_top_grid.png`)

Kiểm tra trực tiếp Top 12 ca FP độ tin cậy cao nhất và Top 12 ca FN khó nhất của `E02` cho thấy 4 nguyên nhân gốc rễ:

1. **Chênh lệch phạm vi / phong cách khung gán nhãn (`~47%` cả FP & FN — 7/12 ca top FP):** Xác nhận trên `6265_FL_GAH_00001` (`fire c=0.89`, `IoU=0.47`), `5971_SM_OLMF_00121` (`c=0.87`), `5322_SM_ENB_00121` (`c=0.86`), `4805_SM_RE_00121` (`c=0.85`), `4615_SM_RE_00241` (`c=0.85`), `3029_SM_VTSP_00121` (`c=0.84`) và `0462_SM_VTSP_00121` (`c=0.83`). `E02` zero-shot có xu hướng khoanh gọn lõi lửa/khói đặc, trong khi GT của bộ dữ liệu thường bao rộng cả vùng khói loang hoặc toàn bộ đám cháy (`0.10 <= IoU < 0.50`), khiến **một sự kiện đồng thời sinh 1 FP và 1 FN**.
2. **Khói đi kèm không được gán nhãn trên các clip cháy `_FL_` (4/12 ca top FP):** Xác nhận trên `4916_FL_VTSP_00241` (`smoke c=0.87`), `3096_FL_VTSP_00001` (`c=0.86`), `3961_FL_VTSP_00241` (`c=0.86`) và `2690_FL_VTSP_00001` (`c=0.86`). Cột khói đen/xám dày đặc bốc lên ngay trên xe đang cháy nhưng khung hình chỉ gán nhãn `fire`, khiến dự đoán `smoke` đúng của `E02` bị tính là FP `background_clutter`.
3. **Nhiễu hậu cảnh tĩnh & ánh sáng nhân tạo:** Bóng chân máy ảnh chiếu lên tường phòng trong `5393_SM_ENB_00001/00121/00241` liên tục kích hoạt FP `smoke` (`c = 0.81–0.85`), còn vùng sáng/đèn phản chiếu (`0214_SM_ENB_00001/00121` và các cảnh đêm) gây ra `171` FP `fire` (`artificial_lighting`).
4. **Khói khuếch tán toàn khung & khói nhỏ trong cảnh tối:** Toàn bộ 12/12 ca top FN (`0214`–`0217_SM_ENB`, `area = 99.3%–100%`) là màn khói mù đồng nhất phủ kín góc camera không có đường biên rõ; ngoài ra `E02` bỏ sót `27` ca khói trắng nhỏ trong phòng tối (`Inf1_smoke_white_dark_*`).

### 7.3 Định Hướng Cải Thiện Rút Ra Từ Phân Tích Lỗi `E02`

1. **Ưu tiên 1 — Tinh chỉnh theo miền dữ liệu (`E03`):** Huấn luyện `YOLO11s` trên tập Train `9,028` ảnh để khắc phục trực tiếp nút thắt số 1 (`~47%` lệch khung định vị), giảm FP từ ánh đèn (`artificial_lighting`) và thích nghi với đặc thù bối cảnh camera CCTV thực tế.
2. **Ưu tiên 2 — Hiệu chỉnh ngưỡng tin cậy theo lớp trên Validation (`E04`):** Vì `46.2%` FP nằm ở dải `0.25–0.40` và cấu trúc lỗi của `fire` khác `smoke`, cần quét ngưỡng riêng từng lớp trên Validation để cắt FP dư thừa mà không làm suy giảm mạnh Recall.
3. **Ưu tiên 3 — Làm mượt nhân quả theo thời gian trên video (`E05`):** Bổ sung xác nhận đa khung hình (`2-of-3`, `3-of-5`, hysteresis, cooldown) ở Giai đoạn 09 để triệt tiêu các xung báo động giả nhất thời trên luồng video liên tục.

---

## 8. Các Phương Pháp Cải Thiện (`E03`, `E04` & `E05` — Thực Thi Trên `RTX 3060 12 GB`)

Để giải quyết trực tiếp các nguyên nhân gốc rễ đã chỉ ra ở Mục 7.3 mà không động tới tập Frozen Test (`1,463` ảnh), ba bước cải thiện bổ trợ nhau đã được lựa chọn và triển khai trên mô hình nền **`E02` (`YOLO11s`)** thay vì các phương án tốn chi phí dựng dữ liệu hoặc tăng độ phức tạp triển khai (như Synthetic Data, Cascade hai tầng hay Distillation):

| Phương pháp | Chi phí tài nguyên & độ trễ | Thời gian thực hiện | Hiệu quả kỳ vọng & thực tế | Lý do lựa chọn |
|---|---|---|---|---|
| **`E03` — Tinh chỉnh theo miền dữ liệu** *(Domain Fine-Tuning)* | **Thấp–Trung bình:** Tận dụng GPU cục bộ (`4.36 GB` VRAM), `0` chi phí gán nhãn mới; **`0 ms`** độ trễ tăng thêm khi chạy | **~75 phút** (`74.69 phút` cho `30` epochs trên RTX 3060) | **Rất cao trên miền CCTV (Val `1,488` ảnh):** `mAP50` `0.4319 -> 0.8565`, `F1` `0.4892 -> 0.8414`, giảm `-78.3%` FP & `-63.9%` FN | Đòn bẩy lớn nhất trên tập Train `9,028` ảnh sẵn có mà vẫn giữ nguyên kiến trúc nhẹ `YOLO11s` |
| **`E04` — Hiệu chỉnh ngưỡng theo lớp** *(Per-Class Threshold Tuning)* | **Rất thấp (~0):** Không huấn luyện lại, chỉ lọc vô hướng ở hậu xử lý (**`0 ms`** chi phí thời gian chạy) | **< 1 phút** (quét `289` cặp ngưỡng `fire × smoke` trên Val) | **Trung bình–Tốt (Val `1,488` ảnh):** Cắt thêm `-26.8%` FP (`246 -> 180`, tổng `-84.1%` vs `E02`), nâng `F1` lên `0.8487`, linh hoạt chọn hồ sơ vận hành | Bổ trợ trực tiếp sau `E03` với chi phí gần như bằng 0 |
| **`E05` — Làm mượt nhân quả theo thời gian** *(Causal Temporal Smoothing)* | **Rất thấp (~0):** Bộ đếm cửa sổ trượt + hysteresis + cooldown trên CPU (**`~0 ms`** độ trễ suy luận, `0` nhìn trước) | **< 1 phút** đánh giá trên `9,239` khung hình (`7` video thực tế) | **Tốt cho luồng video (Mục 9.6):** Nâng `Frame F1` `0.8173 -> 0.8323`, `Any-Hazard F1` `0.8588 -> 0.8708`, giảm `-41.4%` đến `-72.4%` phân đoạn FP giả, xóa `100%` FP lửa trên `phone4` | Khắc phục nhiễu đơn khung và phân mảnh cảnh báo trên video thực tế mà không thay đổi trọng số |

### 8.1 Phương Pháp 1 — Tinh Chỉnh Theo Miền Dữ Liệu (`E03`: `YOLO11s`, `640px`, `30` Epochs)

Khởi tạo từ trọng số tiền huấn luyện `E02` (`firedetect-11s.pt`, `9,428,566` tham số, nạp đủ `499/499` tensor) và tinh chỉnh trên toàn bộ **`9,028` ảnh Train sạch (`9,349` boxes)** thông qua `src/fire_smoke/train.py` & `scripts/run_training.py`:

| Hạng mục | Cấu hình / Kết quả đo thực tế (`RTX 3060 12 GB`) |
|---|---|
| **Cấu hình huấn luyện** | `imgsz=640`, `epochs=30`, `batch=16` (`0` OOM), `patience=10`, `amp=True`, `seed=42`, `workers=2` |
| **Bộ tối ưu & lịch học** | `AdamW` (`lr=0.001667`, `momentum=0.9`, `weight_decay=0.0005`), cosine decay, `close_mosaic=10` (Epochs 21–30) |
| **Thời gian & độ hội tụ** | Hoàn tất `30/30` epochs trong **`74.69 phút`** (`~2.45 phút/epoch`); `val/box_loss` (`1.206 -> 1.035`) và `val/cls_loss` (`1.036 -> 0.684`) giảm đều, không có dấu hiệu overfitting (`training_curves.png`) |
| **Tài nguyên GPU / RAM** | PyTorch peak VRAM `3,828.5 MB` alloc / `4,360.0 MB` reserved (`35.5%` của `12 GB`); NVML peak `5,679.2 MB`; GPU trung bình `85.3%` (`67.3°C`, `127.1 W`); CPU TB `36.2%`; RAM RSS cực đại `3,716.1 MB` |
| **Checkpoint xuất ra** | `models/finetuned/E03_yolo11s_fire_smoke_finetuned_640_best.pt` (`18.27 MB`, `9,428,566` tham số, lớp `{0: 'fire', 1: 'smoke'}`, `SHA-256: 0c2c689e...aab1bf`) |

### 8.2 Phương Pháp 2 — Hiệu Chỉnh Ngưỡng Tin Cậy Theo Lớp Trên Validation (`E04`)

- **Quy trình (`src/fire_smoke/threshold_tuning.py`, `scripts/run_optimization.py`):** Quét ngưỡng tin cậy từ `0.10` đến `0.90` theo bước `0.05` (`17` điểm toàn cục và `17 × 17 = 289` cặp ngưỡng riêng `fire × smoke`) trên toàn bộ **`1,488` ảnh Validation sạch** (`1,551` GT boxes, `eval_iou = 0.50`).
- **Thử nghiệm tách biệt (`E02_thr` — Ablation):** Quét ngưỡng trực tiếp trên mô hình nền `E02` chỉ giúp `F1` tăng **`+0.0097`** (`0.4892 -> 0.4989` tại `conf = 0.30`). Điều này khẳng định **tinh chỉnh theo miền dữ liệu (`E03`) là động lực cải thiện chính**, còn hiệu chỉnh ngưỡng (`E04`) đóng vai trò tinh chỉnh đánh đổi Precision/Recall với chi phí độ trễ bằng `0 ms`.
- **Các điểm vận hành thu được trên `E03` (`E04`, `results/optimized/E04_E03_yolo11s_fire_smoke_finetuned_640_val/`):**

| Hồ sơ vận hành | Ngưỡng (`fire` / `smoke`) | TP | FP | FN | P | R | F1 | Ghi chú ứng dụng |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`E04` — Cân bằng (`Max F1`, chốt chính)** | **`0.40` / `0.35`** | 1,276 | **180** | 275 | 0.8764 | 0.8227 | **0.8487** | Giảm thêm `-26.8%` FP so với `E03` (`246 -> 180`), vượt cả ngưỡng toàn cục tốt nhất `0.40` (`F1 = 0.8470`) |
| *Cảnh báo sớm (`Max Recall @ P >= 0.80`)* | `0.15` / `0.20` | **1,327** | 318 | **224** | 0.8067 | **0.8556** | 0.8304 | Ưu tiên hạn chế tối đa bỏ sót cháy/khói sớm |
| *CCTV ít báo động giả (`Min FP @ R >= 0.80`)* | `0.40` / `0.55` | 1,242 | **145** | 309 | **0.8955** | 0.8008 | 0.8455 | Giảm **`-87.2%`** FP so với `E02` trong khi giữ `R >= 0.80` |

---

## 9. Kết Quả So Sánh Trước / Sau & Kiểm Chứng Thực Tế

> **Quy chuẩn đo lường:** Mục `9.1–9.4` báo cáo kết quả trên **tập Validation sạch không rò rỉ (`1,488` ảnh, `1,551` GT boxes)** dùng để chọn mô hình và chốt ngưỡng; Mục `9.5` báo cáo **kiểm chứng độc lập 1 lần duy nhất trên tập Frozen Test (`1,463` ảnh, `1,511` GT boxes)** với ngưỡng khóa từ Validation; Mục `9.6` báo cáo **kiểm chứng ngoại miền trên 7 video thực tế (`Video_AI/a1_fire`)**. Tất cả đều dùng cấu hình nhất quán (`640x640`, `batch=1`, `eval_iou=0.50`, `nms_iou=0.70`, `RTX 3060 cuda:0`).

### 9.1 Tiến Triển Tổng Thể Từ Baseline `E02` (`E02` -> `E03` -> `E04`)

| Exp | Phương pháp / Điểm vận hành | Ngưỡng (`fire`/`smoke`) | TP | FP | FN | P | R | F1 | mAP50 | mAP50-95 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `E02` | `YOLO11s` Baseline *(Mục 6)* | `0.25` / `0.25` | 869 | 1,133 | 682 | 0.4341 | 0.5603 | 0.4892 | 0.4319 | 0.1965 |
| `E03` | `YOLO11s` Fine-Tuned (`30` ep, `640px`) | `0.25` / `0.25` | **1,305** | 246 | **246** | 0.8414 | **0.8414** | 0.8414 | **0.8565** | **0.5717** |
| `E04` *(Tốt nhất)* | `E03` + Chỉnh ngưỡng riêng theo lớp | `0.40` / `0.35` | 1,276 | **180** | 275 | **0.8764** | 0.8227 | **0.8487** | **0.8565** | **0.5717** |

**Tổng hợp mức cải thiện chính (`E02` Baseline -> `E03` Fine-Tuned -> `E04` Hiệu chỉnh ngưỡng):**
- **Độ chính xác phát hiện & định vị:** `mAP50` tăng **`+0.4246`** (`0.4319 -> 0.8565`, tăng `+98.3%`, gấp `1.98×`) và `mAP50-95` tăng **`+0.3752`** (`0.1965 -> 0.5717`, gấp **`2.91×`**), khẳng định độ khớp khung định vị được nâng cấp toàn diện.
- **Độ cân bằng (`F1`):** Tăng **`+0.3522`** nhờ tinh chỉnh (`0.4892 -> 0.8414`) và tăng thêm **`+0.0073`** nhờ hiệu chỉnh ngưỡng theo lớp lên **`0.8487`** (tổng tăng **`+0.3595`**).
- **Cắt giảm cảnh báo giả (`FP`):** Giảm **`-78.3%`** ở `E03` (`1,133 -> 246`) và giảm tổng **`-84.1%`** ở `E04` (`1,133 -> 180`), nâng Precision từ `0.4341` lên **`0.8764`** (`+0.4423`).
- **Cắt giảm bỏ sót (`FN`):** Giảm **`-63.9%`** ở `E03` (`682 -> 246`, Recall `0.5603 -> 0.8414`) và giảm **`-59.7%`** tại điểm cân bằng `E04` (`682 -> 275`, Recall `0.8227`).

### 9.2 Chi Tiết Theo Từng Lớp & Kích Thước Đối Tượng (`E02` vs `E03` vs `E04`)

| Lớp (`GT`) | Biến thể (Ngưỡng) | TP | FP | FN | P | R | F1 | AP50 | AP50-95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fire` (`642`) | `E02` Baseline (`0.25`) | 354 | 458 | 288 | 0.4360 | 0.5514 | 0.4869 | 0.4158 | 0.1751 |
| `fire` (`642`) | `E03` Fine-Tuned (`0.25`) | **510** | 116 | **132** | 0.8147 | **0.7944** | 0.8044 | **0.8225** | **0.5227** |
| `fire` (`642`) | `E04` Per-Class (`0.40`) | 489 | **83** | 153 | **0.8549** | 0.7617 | **0.8056** | **0.8225** | **0.5227** |
| `smoke` (`909`) | `E02` Baseline (`0.25`) | 515 | 675 | 394 | 0.4328 | 0.5666 | 0.4907 | 0.4480 | 0.2179 |
| `smoke` (`909`) | `E03` Fine-Tuned (`0.25`) | **795** | 130 | **114** | 0.8595 | **0.8746** | 0.8670 | **0.8905** | **0.6207** |
| `smoke` (`909`) | `E04` Per-Class (`0.35`) | 787 | **97** | 122 | **0.8903** | 0.8658 | **0.8779** | **0.8905** | **0.6207** |

- **Triệt tiêu hoàn toàn nhầm lẫn chéo giữa 2 lớp:** Số ca nhầm `fire <-> smoke` giảm từ `10` (`E02`: `10` hộp lửa bị dự đoán thành khói) xuống **`0`** ở cả `E03` và `E04`.
- **Cải thiện đồng đều trên mọi kích thước đối tượng (`E02 -> E03`, `conf = 0.25`):**

| Nhóm kích thước (`GT`) | `E02` mAP50 | `E03` mAP50 | Delta mAP50 | `E02` F1 | `E03` F1 |
|---|---:|---:|---:|---:|---:|
| `area_ratio.small` (`292`) | 0.2202 | **0.4979** | `+0.2777` | 0.4259 | **0.6441** |
| `area_ratio.medium` (`227`) | 0.2517 | **0.6218** | `+0.3701` | 0.3478 | **0.7305** |
| `area_ratio.large` (`1,032`) | 0.4435 | **0.8943** | `+0.4508` | 0.5074 | **0.8794** |
| `pixel_area.medium` (`97`, `32²–96² px²`) | 0.0718 | **0.3710** | `+0.2992` *(5.2×)* | 0.1801 | **0.3781** |

### 9.3 Mức Giảm Lỗi Theo Nguyên Nhân Sau Tinh Chỉnh (`E02 -> E03`, `conf = 0.25`)

Chạy lại đúng quy trình phân tích lỗi Mục 7 trên `E03` (`results/failure_cases/E03_yolo11s_fire_smoke_finetuned_640_val/`) xác nhận các nút thắt của `E02` đều được xử lý mạnh mẽ:

| Nguyên nhân lỗi | `E02` Baseline | `E03` Fine-Tuned | Thay đổi (Delta) |
|---|---:|---:|---:|
| **Tổng False Positives (`FP`)** | **1,133** | **246** | **-78.3%** |
| — `incorrect_bbox_localization` (lệch khung) | 533 | **202** | **-62.1%** |
| — `background_clutter` (nền phức tạp) | 253 | **31** | **-87.7%** |
| — `artificial_lighting` (ánh sáng nhân tạo) | 171 | **6** | **-96.5%** |
| — `low_contrast` (tương phản thấp) | 115 | **2** | **-98.3%** |
| — `small_fire_region` (vùng lửa nhỏ) | 43 | **3** | **-93.0%** |
| — `incorrect_class_prediction` (nhầm lớp) | 15 | **0** | **-100.0%** |
| — `small_or_distant_smoke` (khói nhỏ/xa) | 3 | **2** | **-33.3%** |
| **Tổng False Negatives (`FN`)** | **682** | **246** | **-63.9%** |
| — `incorrect_bbox_localization` (lệch khung) | 323 | **103** | **-68.1%** |
| — `missed_detection_other` (bỏ sót khác) | 159 | **28** | **-82.4%** |
| — `below_conf_threshold_near_miss` (dưới ngưỡng) | 120 | **44** | **-63.3%** |
| — `small_or_distant_smoke` (khói nhỏ/xa) | 37 | **30** | **-18.9%** |
| — `small_fire_region` (vùng lửa nhỏ) | 18 | 36 | `+100.0%` *(nút thắt còn lại)* |
| — `low_contrast` (tương phản thấp) | 13 | **4** | **-69.2%** |
| — `incorrect_class_prediction` (nhầm lớp) | 10 | **0** | **-100.0%** |
| — `poor_illumination` (thiếu sáng) | 2 | **1** | **-50.0%** |

> **Nhận xét chính:** Các nguyên nhân chi phối ở `E02` giảm sâu nhất là `low_contrast` FP (`-98.3%`), `artificial_lighting` FP (`-96.5%`), `background_clutter` FP (`-87.7%`), `missed_detection_other` FN (`-82.4%`) và `incorrect_bbox_localization` (`-62.1%` FP / `-68.1%` FN). Phần tồn đọng đáng lưu ý nhất sau tinh chỉnh là các vùng cháy/khói kích thước nhỏ (`36` FN `small_fire_region` do mô hình thận trọng hơn với đốm sáng nhỏ — đổi lại cắt `43 -> 3` FP, cùng `30` FN `small_or_distant_smoke`).

### 9.4 Bảo Toàn Chi Phí Triển Khai

`E03` giữ nguyên hoàn toàn kiến trúc `YOLO11s` (`9,428,566` tham số, `18.27 MB`), bảo toàn tốc độ và tài nguyên suy luận như đã đo ở Mục 6.2 (`57.70 FPS` model-only / `38.95 FPS` E2E / `130.0 MB` PyTorch reserved VRAM trên `RTX 3060`). Bước lọc ngưỡng riêng theo lớp `E04` và bộ lọc thời gian `E05` chỉ thực hiện phép so sánh vô hướng trên lịch sử khung hình ở hậu xử lý nên phát sinh **`~0 ms`** chi phí thời gian chạy.

### 9.5 Kiểm Chứng Cuối Cùng Trên Tập Frozen Test (`1,463` Ảnh, `1,511` GT Boxes)

Sau khi cố định toàn bộ trọng số (`E03`) và ngưỡng riêng theo lớp (`E04`: `fire=0.40, smoke=0.35`) hoàn toàn trên Validation, tập **Frozen Test (`1,463` ảnh, `782` fire / `729` smoke, `test_manifest_hash: 09ed5983...`)** được mở khóa **đúng 1 lần duy nhất** qua `scripts/run_frozen_test.py --confirm-frozen-test` (`results/frozen_test/`):

| Exp | Phương pháp / Điểm vận hành | Ngưỡng (`fire`/`smoke`) | TP | FP | FN | P | R | F1 | mAP50 | mAP50-95 | `fire` F1 / AP50 | `smoke` F1 / AP50 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E02` | `YOLO11s` Baseline | `0.25` / `0.25` | 773 | 1,077 | 738 | 0.4178 | 0.5116 | 0.4600 | 0.4036 | 0.1818 | `0.4844` / `0.4362` | `0.4361` / `0.3709` |
| `E03` | `YOLO11s` Fine-Tuned (`30` ep, `640px`) | `0.25` / `0.25` | **1,244** | 236 | **267** | 0.8405 | **0.8233** | 0.8318 | **0.8489** | **0.5871** | `0.7981` / `0.7897` | `0.8658` / `0.9081` |
| **`E04` *(Chốt)*** | `E03` + Ngưỡng khóa từ Val *(không chỉnh trên Test)* | `0.40` / `0.35` | 1,218 | **165** | 293 | **0.8807** | 0.8061 | **0.8417** | **0.8489** | **0.5871** | **`0.8017`** / `0.7897` | **`0.8821`** / `0.9081` |

- **Khả năng tổng quát hóa cực tốt trong miền CCTV (Val -> Frozen Test):** `E03` chỉ chênh **`-0.0076`** về `mAP50` (`0.8565 -> 0.8489`) và thậm chí tăng **`+0.0154`** về `mAP50-95` (`0.5717 -> 0.5871`), tăng gấp **`2.10×`** `mAP50` và **`3.23×`** `mAP50-95` so với `E02` (`0.4036` / `0.1818`). Cặp ngưỡng `E04` (`0.40/0.35`) khóa từ Validation chuyển giao nguyên vẹn sang Test: nâng `F1` từ `0.8318 -> 0.8417` (`-0.0070` so với Val `0.8487`), giảm thêm **`-30.1%`** FP so với `E03` (`236 -> 165`, tổng giảm **`-84.7%`** so với `E02`), và giữ **`0`** ca nhầm lớp `fire <-> smoke` (giảm từ `5` ca ở `E02`).
- **Xác thực giới hạn vật lý với đối tượng siêu nhỏ (`< 32² px²`, `51` boxes chỉ có ở Frozen Test):** Trên nhóm `pixel_area.small` (`51` boxes `< 32×32 px`), cả `E02`, `E03` và `E04` đều đạt **`0/51` TP** tại ngưỡng vận hành (`E03 mAP50 = 0.0362`), trong khi nhóm `pixel_area.medium` (`136` boxes, `32²–96² px²`) tăng mạnh `mAP50` từ `0.1642 -> 0.4668` (**`2.8×`**) và `F1` từ `0.1626 -> 0.5310` (**`3.3×`**), còn nhóm `pixel_area.large` (`1,324` boxes) đạt `mAP50 = 0.8938` (`E04 F1 = 0.8719`). Nguyên nhân trực tiếp là ảnh `1920×1080` khi co về `640×640` nén hộp `< 32 px` xuống `< 10.7 px`, vượt dưới giới hạn độ nhạy của bản đồ đặc trưng P3 (stride 8) — khẳng định bằng thực nghiệm rằng `imgsz = 960` hoặc suy luận chia ô (SAHI) là bước nâng cấp cần thiết cho tia lửa siêu nhỏ.

### 9.6 Đánh Giá Trên 7 Video Thực Tế, Xác Định Phân Đoạn & Làm Mượt Thời Gian (`E05`)

Toàn bộ `7` video đánh giá do đề bài cung cấp trong `Video_AI/a1_fire/` (`3` video CCTV nhà xưởng H.264 `1920×1080` @ `24 fps` và `4` video điện thoại cầm tay HEVC dọc `1080×1920` @ `30 fps`, tổng `9,239` khung hình / `314.24 giây`) được đánh giá trực tiếp trên `RTX 3060 (12 GB)` (`640×640`, `batch=1`, `nms_iou=0.70`) qua `scripts/run_video_evaluation.py`. Mốc thời gian chuẩn (Ground Truth) gồm `11` sự kiện cháy/khói được xác minh trực quan bằng bảng khung hình định kỳ (`results/video_evaluation/contact_sheets*`) và khóa tại `data/ground_truth/video_events.csv`.

- **Hiệu năng suy luận đo thực tế trên luồng video (9,239 khung hình, `RTX 3060 12 GB`):**
  - `E02` (`YOLO11s` Baseline): **`59.06 FPS`** model-only (`16.93 ms/khung`), **`35.03 FPS`** E2E giải mã+suy luận (`28.55 ms/khung`), PyTorch Peak VRAM `106.87 / 162.0 MB`, NVML Max `1,194.97 MB`, GPU Util `37.2%` TB (`46.0%` đỉnh), `57.0°C`, `52.31 W`, CPU `21.22%`, RAM `1,604.51 MB`.
  - `E03` (`YOLO11s` Fine-Tuned): **`60.79 FPS`** model-only (`16.45 ms/khung`), **`36.39 FPS`** E2E (`27.48 ms/khung`), PyTorch Peak VRAM `129.94 / 182.0 MB`, NVML Max `1,482.54 MB`, GPU Util `37.22%` TB (`49.0%` đỉnh), `60.0°C`, `35.44 W`, CPU `20.97%`, RAM `1,643.23 MB`.
  - Cả hai mô hình đều vượt ngưỡng thời gian thực `24–30 FPS` ngay cả trên luồng HEVC `1080×1920` giải mã bằng CPU.

- **So sánh các cấu hình làm mượt nhân quả theo thời gian (`E05`, `0` nhìn trước, hysteresis hạ ngưỡng `0.20`, cooldown `5.0s`):**

| Cấu hình (`fire / smoke` thr) | Frame P | Frame R | Frame F1 | Neg FP Frames (`FPR`) | Spurious FP Segs | Tổng Segs | Onset Delay | Any-Hazard F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `E02_baseline_single_frame` (`0.25/0.25`) | 0.8844 | 0.7596 | 0.8173 | 875 (`9.06%`) | 145 | 676 | 4.67s | 0.8588 |
| `E05_E02_consecutive_3` | **0.8984** | 0.6982 | 0.7857 | **696 (`7.20%`)** | **40 (`-72.4%`)** | **264 (`-60.9%`)** | 5.43s | 0.8228 |
| `E05_E02_k_of_n_2_of_3` | 0.8908 | 0.7603 | 0.8204 | 822 (`8.51%`) | 71 | 388 | 5.36s | 0.8604 |
| `E05_E02_k_of_n_3_of_5` | 0.8928 | 0.7630 | 0.8228 | 808 (`8.36%`) | 77 | 407 | 5.36s | 0.8617 |
| **`E05_E02_k_of_n_5_of_10` *(Chọn)*** | 0.8976 | **0.7759** | **0.8323** | 780 (`8.07%`) | 85 (`-41.4%`) | 466 | 5.43s | **0.8708** |
| `E04_finetuned_single_frame` (`0.40/0.35`) | 0.7166 | 0.0510 | 0.0953 | 178 (`1.84%`) | 7 | 105 | 1.08s | 0.1054 |

- **Xác định phân đoạn cháy/khói theo từng video (`GT` vs `E05_E02_k_of_n_5_of_10` & đối chiếu `E04`):**

| Video (Thông số) | Phân đoạn GT (`video_events.csv`) | Phân đoạn phát hiện `E05` *(tổng thời lượng kích hoạt)* | Đối chiếu `E04` & Ghi nhận lỗi thực tế |
|---|---|---|---|
| `factory1.mp4` (`1080p, 24fps, 8.04s`) | `smoke 2.25–8.04s`, `fire 2.75–8.04s` | `fire 4.29–8.04s` (`3.75s`), `smoke 5.50–8.04s` (`2.54s`) | `0` FP giai đoạn sạch `0–2.25s`; `E04` bắt `fire 4.25–8.04s`, bỏ sót khói đen (`0s`). |
| `factory2.mp4` (`1080p, 24fps, 8.04s`) | `smoke 2.25–8.04s`, `fire 4.25–8.04s` | `smoke 2.96–8.04s` (`5.08s`), `fire 4.42–8.04s` (`3.62s`) | `0` FP giai đoạn sạch `0–2.25s`; `E04` bắt `fire 4.33–8.04s`, `smoke 3.25–4.46s` (`0.83s`). |
| `factory3.mp4` (`1080p, 24fps, 15.04s`) | `smoke 11.00–15.04s`, `fire 11.25–15.04s` | `fire 4.54–15.04s` (`10.50s`), `smoke 11.96–15.04s` (`3.08s`) | **`E05` xóa sạch FP khói đầu clip (`0–1.2s`) của `E02`**; cả `E02` & `E04` đều nhận nhầm áo phản quang cam (`4.38–11.25s`) là `fire`. |
| `phone1.mp4` (`1080×1920, 30fps, 52.28s`) | `fire 0.00–52.27s` | `fire 0.13–52.27s` (`50.97s` = `97.5%`), `smoke 0.13–3.43s` (`3.20s`) | `E05` bám sát toàn bộ sự kiện; `E04` chỉ kích hoạt `1.23s` do lệch miền dọc/ngoài trời. |
| `phone2.mp4` (`1080×1920, 30fps, 92.65s`) | `fire 0.00–92.65s`, `smoke 0.00–16.00s` | `fire 0.20–91.98s` (`82.93s`), `smoke 3.17–92.25s` (`2.63s`) | `E05` ổn định trên lửa cháy mạnh; `E04` chỉ kích hoạt `0.43s` lửa. |
| `phone3.mp4` (`1080×1920, 30fps, 109.59s`) | `fire 28.00–109.58s` | `fire 0.97–109.58s` (`83.89s`), `smoke 30.91–85.08s` (`1.40s`) | FP của `E02/E05` trong `0–28s` đến từ vệt sơn vàng trên nền bê tông; `E04` chỉ kích hoạt `0.76s` lửa. |
| `phone4.mp4` (`1080×1920, 30fps, 28.61s`) | `smoke 0.00–28.61s` (**không lửa**) | **`fire None`**, `smoke 0.17–26.60s` (`6.10s`) | **`E05` triệt tiêu 100% `8` cụm FP lửa của `E02` (`9.34–13.54s`)**; `E04` đạt `0` FP lửa và bắt `3.06s` khói trắng. |

- **Ba phát hiện kỹ thuật cốt lõi từ kiểm thử video thực tế:**
  1. **Làm mượt nhân quả `E05` cải thiện rõ rệt độ ổn định với `0 ms` chi phí:** `E05_E02_k_of_n_5_of_10` nâng đồng thời `Frame P` (`0.8844 -> 0.8976`), `Frame R` (`0.7596 -> 0.7759`), `Frame F1` (`0.8173 -> 0.8323`) và `Any-Hazard F1` (`0.8588 -> 0.8708`), giảm **`-41.4%`** số phân đoạn FP giả (`145 -> 85`), xóa **100%** báo động giả lửa trên `phone4.mp4` và khói giả đầu clip `factory3.mp4`. Trong kịch bản cần cắt nhiễu cực mạnh, `E05_E02_consecutive_3` giảm tới **`-72.4%`** phân đoạn FP giả (`145 -> 40`) và **`-60.9%`** phân mảnh cảnh báo (`676 -> 264`).
  2. **Lệch miền & quên thảm khốc (OOD Domain Shift / Catastrophic Forgetting) của `E03/E04` trên video cầm tay góc dọc (`phone1–3`):** Dù `E03/E04` tổng quát hóa xuất sắc trong miền CCTV (Mục 9.5: `Frozen Test mAP50 = 0.8489`, `F1 = 0.8417`) và bắt sắc nét đám cháy nhà xưởng (`factory1–2`, `0` FP lửa trên `factory1–2, phone4`), việc tinh chỉnh toàn mạng 30 epoch chỉ trên ảnh CCTV ngang cố định khiến mô hình tụt Recall mạnh khi gặp video điện thoại dọc quay cận cảnh ngoài trời nắng (`phone1–3`, đẩy `Frame R` tổng trên 7 video xuống `5.10%`). Đồng thời, sai lệch bỏ trống nhãn khói đen đi kèm lửa trong các clip `_FL_` ở tập huấn luyện (đã phát hiện ở Mục 7.2) trực tiếp làm `E03/E04` bỏ qua khói đen khi có lửa (`factory1, factory3`) dù vẫn bắt được khói trắng đứng độc lập ở `phone4`.
  3. **Bẫy mẫu âm công nghiệp (Hard-Negative Traps):** Cả `E02` (`conf ~ 0.56`) và `E03/E04` (`conf ~ 0.80`) đều nhận nhầm áo bảo hộ phản quang màu cam ở `factory3.mp4` (`4.38–11.25s`) là `fire`, còn `E02` nhận nhầm vệt sơn vàng trên sàn bê tông ở `phone3.mp4` (`0–28s`) là `fire` — khẳng định trực tiếp nhu cầu bổ sung mẫu âm khó có trang phục PPE/nền công nghiệp vào vòng huấn luyện tiếp theo.
- **Tài liệu trực quan & demo kiểm chứng:** Biểu đồ timeline 7 video (`results/video_evaluation/video_timeline_comparison.png`), bảng toàn bộ phân đoạn (`results/video_evaluation/detected_segments.csv`), và 4 video demo đối chiếu trực tiếp `E02` vs `E05` (`results/demo_videos/{factory1,factory2,factory3,phone4}_compare_E02_vs_E05.mp4`).

---

## 10. Hạn Chế Và Hướng Phát Triển

Ghi nhận tổng hợp từ toàn bộ thực nghiệm (Validation, Frozen Test và 7 Video thực tế trên `RTX 3060 12 GB`):
1. **Rủi ro lệch miền (OOD Domain Shift) khi tinh chỉnh đơn miền:** Thực nghiệm đối chiếu giữa Mục 9.5 và Mục 9.6 cho thấy `E03/E04` đạt `mAP50 = 0.8489` trên Frozen Test cùng miền CCTV nhưng bị suy giảm Recall nặng trên video điện thoại dọc quay cận cảnh ngoài trời (`phone1–3`). Hướng khắc phục ưu tiên: tinh chỉnh hỗn hợp đa miền (trộn lại mẫu D-Fire/cận cảnh ngoài trời với dữ liệu CCTV theo tỷ lệ 30/70), đóng băng một phần backbone hoặc giảm learning rate (`lr0 <= 0.001`) để tránh quên thảm khốc (catastrophic forgetting).
2. **Thiếu mẫu âm công nghiệp khó (`0%` negative samples trong tập huấn luyện):** Việc thiếu khung hình nền sạch khiến cả `E02` lẫn `E03/E04` dễ dính báo động giả trên áo phản quang cam (`factory3.mp4`) và vệt sơn vàng (`phone3.mp4`). Cần bổ sung `10–20%` khung hình mẫu âm khó (PPE cam/vàng, đèn nhà xưởng, hàn cắt, phản chiếu mặt sàn) trước khi triển khai 24/7.
3. **Giới hạn độ phân giải đầu vào `640×640` với đám cháy siêu nhỏ (`< 32² px²`):** Kiểm chứng trên Frozen Test (Mục 9.5) xác nhận cả `E02`, `E03` và `E04` đều đạt `0/51` TP trên nhóm hộp siêu nhỏ `< 32×32 px` (do bị nén còn `< 10.7 px` ở đầu vào `640px`), dù nhóm trung bình (`32²–96² px²`) đã tăng `2.8× mAP50`. Tinh chỉnh ở độ phân giải cao hơn (`imgsz = 960`) hoặc suy luận chia ô (SAHI/tiled inference) là giải pháp trực tiếp nhất cho tia lửa siêu nhỏ ban đầu.
4. **Thiếu nhất quán gán nhãn khói đi kèm lửa trong tập huấn luyện:** Các clip `_FL_` bỏ trống nhãn `smoke` trên cột khói đen đi kèm lửa (Mục 7.2) đã trực tiếp gây ức chế phát hiện khói đen của `E03/E04` trên `factory1` và `factory3`. Cần rà soát gán bổ sung nhãn `smoke` cho các khung hình có cả lửa và khói.
5. **Giấy phép trọng số nền & tối ưu suy luận đa luồng:** Trọng số nền `leeyunjai/yolo11-firedetect` không công bố rõ giấy phép và kế thừa AGPL-3.0 của Ultralytics (triển khai thương mại cần huấn luyện lại từ kiến trúc có giấy phép thương mại phù hợp); đồng thời cần xuất TensorRT FP16 kết hợp giải mã phần cứng NVDEC (vì giải mã CPU chiếm `~30–40%` độ trễ E2E trên video Full HD/HEVC).

---

## Phụ Lục A — Lệnh Tái Lập, Tệp Kết Quả & Xác Thực

- **Hiệu chuẩn ngưỡng dHash thực nghiệm (`results/dataset_analysis/duplicate_images.csv`):** Tỷ lệ khớp cùng điểm camera giữa các cặp ảnh chéo Train/Val gốc: `Hamming=0`: `607/609 (99.7%)`, `1`: `1,294/1,303 (99.3%)`, `2`: `1,619/1,632 (99.2%)`, `3`: `1,822/1,846 (98.7%)`, `4`: `1,783/1,838 (97.0%)`, `5`: `1,743/1,824 (95.6%)`, `6`: `1,666/1,792 (93.0%)`. Ngưỡng được cố định ở `<= 3` trong `configs/data.yaml`.
- **Tệp kết quả Giai đoạn 02–03:** `results/dataset_analysis/*` (8 báo cáo + 7 biểu đồ PNG), `data/manifests/*` (`manifest_hash: ca08a9ee...`, `test_manifest_hash: 09ed5983...`; khớp 100% bit-for-bit danh sách tệp của cả 3 tập `train`/`val`/`test`), và `data/processed/fire_smoke/data.yaml`.
- **Tệp kết quả Giai đoạn 04–05 (`results/baseline/` — Đã đồng bộ trên `1,488` ảnh Val):** `model_metadata.json`, `model_comparison.csv`, `model_selection.md`, `baseline_summary.json`, cùng hai thư mục `E01_yolov8n_fire_smoke_val/` và `E02_yolo11s_fire_smoke_val/`.
- **Tệp kết quả Giai đoạn 06 (`results/benchmark/` — Xác thực trên `RTX 3060 12 GB`):** `benchmark_results.json`, `benchmark_summary.csv`, `benchmark_report.md`, và `latency_comparison.png`.
- **Tệp kết quả Giai đoạn 07 (`results/failure_cases/E02_yolo11s_fire_smoke_val/` — Đã đồng bộ trên `1,488` ảnh Val):** `fp_cases.csv` (`1,133` dòng), `fn_cases.csv` (`682` dòng), `failure_summary.json`, `failure_analysis.md`, `fp_images/` (`50` ảnh), `fn_images/` (`50` ảnh), `fp_top_grid.png`, `fn_top_grid.png`, và `failure_breakdown.png`.
- **Tệp kết quả Giai đoạn 08 (Đã đồng bộ trên `1,488` ảnh Val, `RTX 3060 12 GB`):**
  - Trọng số tinh chỉnh: `models/finetuned/E03_yolo11s_fire_smoke_finetuned_640_best.pt` (`SHA-256: 0c2c689ecce34f4c9baf5a3c5561523f882e47e71f76d6fc1acdca0de0aab1bf`).
  - Lượt huấn luyện & đánh giá Val (`results/training/E03_yolo11s_fire_smoke_640/`): `training_summary.json`, `training_report.md`, `training_curves.png`, `dataset_resolved.yaml`, `config_snapshot.json`, `ultralytics_run/results.csv`, `eval_val/{metrics.json,raw_predictions.csv,raw_predictions.json}`, và `results/training/latest_training_summary.json`.
  - Hiệu chỉnh ngưỡng (`results/optimized/E04_E03_yolo11s_fire_smoke_finetuned_640_val/` & thử nghiệm tách biệt `E02_thr_E02_yolo11s_fire_smoke_val/`): `threshold_tuning_summary.json`, `threshold_tuning_report.md`, `global_sweep.csv`, `per_class_sweep.csv`, `threshold_curves.png`, và `results/optimized/latest_threshold_tuning.json`.
  - Phân tích lỗi sau huấn luyện (`results/failure_cases/E03_yolo11s_fire_smoke_finetuned_640_val/`): `fp_cases.csv` (`246` dòng), `fn_cases.csv` (`246` dòng), `failure_summary.json`, `failure_analysis.md`, `fp_images/` (`50` ảnh), `fn_images/` (`50` ảnh), `fp_top_grid.png`, `fn_top_grid.png`, và `failure_breakdown.png`.
- **Tệp kết quả Kiểm chứng Frozen Test (`results/frozen_test/` — Mở khóa 1 lần duy nhất trên `1,463` ảnh Test, `RTX 3060 12 GB`):** `frozen_test_comparison.csv`, `frozen_test_summary.json`, `frozen_test_report.md`, cùng `E02_yolo11s_fire_smoke_test/`, `E03_yolo11s_fire_smoke_finetuned_640_test/`, và `E04_per_class_threshold_test/`.
- **Tệp kết quả Giai đoạn 09 (Đánh giá 7 video `Video_AI/a1_fire` & Làm mượt thời gian `E05`, `RTX 3060 12 GB`):**
  - Mốc GT sự kiện xác minh trực quan: `data/ground_truth/video_events.csv` (`11` sự kiện trên `7` video).
  - Kết quả đánh giá (`results/video_evaluation/`): `video_metadata.csv`, `video_hardware_benchmark.csv`, `temporal_comparison.csv`, `detected_segments.csv`, `video_evaluation_summary.json`, `video_evaluation_report.md`, `video_timeline_comparison.png`, `frame_predictions/{E02,E03}_frame_predictions.json`, `video_failure_samples/`.
  - Video demo đối chiếu (`results/demo_videos/`): `factory1_compare_E02_vs_E05.mp4`, `factory2_compare_E02_vs_E05.mp4`, `factory3_compare_E02_vs_E05.mp4`, `phone4_compare_E02_vs_E05.mp4`.
- **Các lệnh tái lập chính xác đã chạy trên `RTX 3060 (12 GB)` (`.venv`, Python `3.14.5`):**
  ```powershell
  # Giai đoạn 01 — Kiểm tra môi trường (RTX 3060 12 GB + CUDA 12.6)
  .\.venv\Scripts\python.exe scripts/check_environment.py

  # Giai đoạn 03 — Chia tập cân bằng không rò rỉ (Option A + --balance-val-test: 9,028 Train / 1,488 Val / 1,463 Test)
  .\.venv\Scripts\python.exe scripts/prepare_dataset.py --apply-split --dataset-root "C:\project\orbro_techassign\data\raw\fire&smoke" --copy-mode hardlink --group-overrides data/manifests/manual_group_overrides.csv --resolve-val-leakage reallocate_to_train --exclude-missing-labels --balance-val-test --skip-plots

  # Giai đoạn 04 — Xác thực & tải mô hình 2 lớp tiền huấn luyện
  .\.venv\Scripts\python.exe scripts/download_models.py

  # Giai đoạn 05 — Đánh giá Baseline & Chọn mô hình trên Validation (1,488 ảnh Val)
  .\.venv\Scripts\python.exe scripts/run_baseline.py --split val

  # Giai đoạn 06 — Đo chuẩn phần cứng (RTX 3060 GPU vs i5-10400F CPU + NVML + psutil)
  .\.venv\Scripts\python.exe scripts/run_benchmark.py

  # Giai đoạn 07 — Phân tích ca lỗi trên Validation (E02 YOLO11s, 1,488 ảnh Val)
  .\.venv\Scripts\python.exe scripts/run_failure_analysis.py --split val

  # Giai đoạn 08 (Phương pháp 1) — Tinh chỉnh E03 (YOLO11s, imgsz=640, epochs=30, batch=16) & đồng bộ Val (--eval-only)
  .\.venv\Scripts\python.exe scripts/run_training.py --confirm-training --imgsz 640 --epochs 30 --batch 16
  .\.venv\Scripts\python.exe scripts/run_training.py --eval-only

  # Giai đoạn 08 (Phương pháp 2) — Hiệu chỉnh ngưỡng E04 (và thử nghiệm tách biệt E02_thr, 1,488 ảnh Val)
  .\.venv\Scripts\python.exe scripts/run_optimization.py
  .\.venv\Scripts\python.exe scripts/run_optimization.py --experiment-dir results/baseline/E02_yolo11s_fire_smoke_val --experiment-id E02_thr

  # Giai đoạn 08 (Chẩn đoán) — Phân tích ca lỗi sau tinh chỉnh (E03, 1,488 ảnh Val)
  .\.venv\Scripts\python.exe scripts/run_failure_analysis.py --experiment-dir results/training/E03_yolo11s_fire_smoke_640/eval_val --split val

  # Kiểm chứng cuối cùng 1 lần duy nhất trên Frozen Test (1,463 ảnh Test — E02, E03, E04 ngưỡng khóa từ Val)
  .\.venv\Scripts\python.exe scripts/run_frozen_test.py --confirm-frozen-test

  # Giai đoạn 09 — Đánh giá 7 video thực tế, xác định phân đoạn, làm mượt thời gian E05 & xuất video demo
  .\.venv\Scripts\python.exe scripts/run_video_evaluation.py --videos-dir Video_AI/a1_fire --ground-truth data/ground_truth/video_events.csv
  ```
- **Xác thực kiểm thử tự động:** `.\.venv\Scripts\python.exe -m pytest -v` — **`37 passed in 53.09s`** trên 11 tệp kiểm thử (`tests/test_benchmark_and_failure.py`, `tests/test_config.py`, `tests/test_dataset_audit.py`, `tests/test_dataset_split.py`, `tests/test_environment.py`, `tests/test_inference_integration.py`, `tests/test_metrics.py`, `tests/test_model_registry.py`, `tests/test_training_and_tuning.py`, `tests/test_video_and_temporal.py`, và `tests/test_yolo_utils.py`).
