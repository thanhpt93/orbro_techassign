# ORBRO-Fire-Smoke-Detection-A1

**Ngôn ngữ:** **Tiếng Việt** · [English](README_EN.md) · [한국어](README_KO.md)  
**Bài đánh giá:** ORBRO Vina AI Engineer Technical Assessment — **Task A1: Cải thiện hiệu suất phát hiện hỏa hoạn (lửa & khói) trong video**  
**Báo cáo chính (2 trang A4):** [`A1_Report_2Page_EN.pdf`](reports/A1_Report_2Page_EN.pdf) (EN) · [`A1_Report_2Page_KO.pdf`](reports/A1_Report_2Page_KO.pdf) (KO) · [`A1_Report_2Page_VI.pdf`](reports/A1_Report_2Page_VI.pdf) (VI) · Markdown: [`EN`](reports/A1_Report_2Page_EN.md) · [`KO`](reports/A1_Report_2Page_KO.md) · [`VI`](reports/A1_Report_2Page_VI.md)  
**Báo cáo kỹ thuật đầy đủ (Phụ lục chi tiết):** [`EN`](reports/A1_Report_EN.md) · [`KO`](reports/A1_Report_KO.md) · [`VI`](reports/A1_Report_VI.md)

Pipeline Python dạng module, tái lập hoàn toàn (reproducible) phục vụ kiểm toán dữ liệu chống rò rỉ, chọn mô hình 2 lớp (`0: fire`, `1: smoke`), đo chuẩn phần cứng GPU/CPU, phân tích lỗi FP/FN, tinh chỉnh theo miền (`E03`), hiệu chỉnh ngưỡng theo lớp (`E04`), kiểm chứng độc lập trên Frozen Test (`1,463` ảnh) và đánh giá trên 7 video thực tế kèm bộ lọc làm mượt nhân quả theo thời gian (`E05`).

> **Nguyên tắc toàn vẹn:** Toàn bộ số liệu báo cáo đều được đo thực tế trên dữ liệu và phần cứng cục bộ (`NVIDIA GeForce RTX 3060 12 GB`). Dữ liệu thô được giữ nguyên chỉ đọc (read-only); tập **Frozen Test (`1,463` ảnh)** được khóa cứng trong suốt quá trình phát triển và chỉ mở khóa 1 lần cuối cùng qua cờ `--confirm-frozen-test` với ngưỡng chốt từ Validation.

---

## 1. Cấu Trúc Thư Mục Chính

```text
ORBRO-Fire-Smoke-Detection-A1/
├── README.md                           # Hướng dẫn cài đặt, chạy & tái lập kết quả (Tiếng Việt)
├── README_EN.md                        # Hướng dẫn cài đặt, chạy & tái lập kết quả (Tiếng Anh)
├── README_KO.md                        # Hướng dẫn cài đặt, chạy & tái lập kết quả (Tiếng Hàn)
├── requirements.txt                    # Danh sách thư viện đã khóa phiên bản
├── pyproject.toml                      # Cấu hình gói orbro-fire-smoke-detection-a1
├── configs/                            # Toàn bộ tham số (project, data, models, training, evaluation, temporal)
├── data/
│   ├── raw/fire&smoke/                 # Dữ liệu thô gốc (chỉ đọc)
│   ├── processed/fire_smoke/           # Tập sạch không rò rỉ: train (9,028) / val (1,488) / test (1,463) + data.yaml
│   ├── ground_truth/video_events.csv   # Mốc GT 11 sự kiện cháy/khói xác minh trực quan trên 7 video
│   └── manifests/                      # split_manifest.csv, split_summary.json, leakage_report.csv, manual_group_overrides.csv
├── Video_AI/a1_fire/                   # 7 video thực tế đề bài cung cấp (factory1–3.mp4, phone1–4.mp4)
├── models/
│   ├── pretrained/                     # E01 (YOLOv8n), E02 (YOLO11s) đã xác thực SHA-256
│   └── finetuned/                      # E03_yolo11s_fire_smoke_finetuned_640_best.pt
├── src/fire_smoke/                     # Mã nguồn chính (audit, split, metrics, evaluate, benchmark, failure_analysis, train, threshold_tuning, temporal_smoothing, video_evaluation)
├── scripts/                            # CLI Windows/PowerShell cho từng giai đoạn (đều hỗ trợ --help)
├── tests/                              # Bộ kiểm thử tự động pytest (11 tệp, 37 test passed)
├── results/
│   ├── environment/                    # Báo cáo môi trường phần cứng/phần mềm thực tế
│   ├── dataset_analysis/               # Báo cáo & biểu đồ kiểm toán dữ liệu
│   ├── baseline/                       # Kết quả so sánh E01 vs E02 trên Validation
│   ├── benchmark/                      # Đo chuẩn FPS / VRAM / GPU Util / CPU / RAM + biểu đồ
│   ├── failure_cases/                  # Phân tích FP/FN + lưới ảnh fp_top_grid.png / fn_top_grid.png (E02 & E03)
│   ├── training/                       # Kết quả huấn luyện E03 (30 epochs) & training_curves.png
│   ├── optimized/                      # Quét ngưỡng E04 (Val-only) & threshold_curves.png
│   ├── frozen_test/                    # Kiểm chứng 1 lần duy nhất trên Frozen Test (E02 vs E03 vs E04)
│   ├── video_evaluation/               # Đánh giá 7 video, detected_segments.csv, temporal_comparison.csv, video_timeline_comparison.png
│   └── demo_videos/                    # 4 video demo đối chiếu trực tiếp E02 vs E05 (*_compare_E02_vs_E05.mp4)
└── reports/
    ├── A1_Report_2Page_EN.pdf          # Báo cáo chính chuẩn 2 trang A4 — Tiếng Anh (PDF sẵn sàng nộp)
    ├── A1_Report_2Page_EN.md           # Bản nguồn Markdown 2 trang A4 — Tiếng Anh
    ├── A1_Report_2Page_KO.pdf          # Báo cáo chính chuẩn 2 trang A4 — Tiếng Hàn (PDF sẵn sàng nộp)
    ├── A1_Report_2Page_KO.md           # Bản nguồn Markdown 2 trang A4 — Tiếng Hàn
    ├── A1_Report_2Page_VI.pdf          # Báo cáo chính chuẩn 2 trang A4 — Tiếng Việt (PDF sẵn sàng nộp)
    ├── A1_Report_2Page_VI.md           # Bản nguồn Markdown 2 trang A4 — Tiếng Việt
    ├── figures_2page_en/               # 4 biểu đồ & ảnh minh họa 300 DPI (Tiếng Anh)
    ├── figures_2page_ko/               # 4 biểu đồ & ảnh minh họa 300 DPI (Tiếng Hàn)
    ├── figures_2page/                  # 4 biểu đồ & ảnh minh họa 300 DPI (Tiếng Việt)
    ├── A1_Report_EN.md                 # Báo cáo kỹ thuật đầy đủ (Phụ lục chuyên sâu) — Tiếng Anh
    ├── A1_Report_KO.md                 # Báo cáo kỹ thuật đầy đủ (Phụ lục chuyên sâu) — Tiếng Hàn
    ├── A1_Report_VI.md                 # Báo cáo kỹ thuật đầy đủ (Phụ lục chuyên sâu) — Tiếng Việt
    ├── AI_Usage_Log.md                 # Nhật ký sử dụng AI (11 phiên tương tác thực tế)
    ├── AI_Retrospective.md             # Đánh giá quá trình sử dụng AI — Tiếng Việt (~455 chữ / 411 chữ nội dung)
    ├── AI_Retrospective_EN.md          # AI Usage Retrospective — Tiếng Anh
    ├── AI_Retrospective_KO.md          # AI 활용 회고 — Tiếng Hàn
    ├── References.md                   # Danh sách nguồn trích dẫn kèm URL & ngày truy cập — Tiếng Việt
    ├── References_EN.md                # References — Tiếng Anh
    └── References_KO.md                # 참고 문헌 및 출처 목록 — Tiếng Hàn
```

---

## 2. Môi Trường Thực Thi Đã Xác Thực

Ghi nhận tự động qua `scripts/check_environment.py` (`results/environment/environment.json`):

| Thành phần | Phiên bản / Cấu hình đo thực tế |
|---|---|
| Hệ điều hành | Windows 11 (`Windows-11-10.0.26100-SP0`, AMD64) |
| CPU / RAM | `Intel(R) Core(TM) i5-10400F @ 2.90GHz` (`6` nhân / `12` luồng) · `15.93 GB` RAM |
| GPU / Driver / CUDA | `NVIDIA GeForce RTX 3060 (12 GB VRAM)` · Driver `610.88` · CUDA Driver `13.3` · CUDA Runtime `12.6` · cuDNN `91002` |
| Python / Deep Learning | `Python 3.14.5` (`.venv`) · `PyTorch 2.14.1+cu126` · `Torchvision 0.29.1+cu126` · `Ultralytics 8.4.117` |
| Thư viện lõi | `opencv-python 5.0.0`, `numpy 2.5.4`, `pandas 3.1.2`, `matplotlib 3.11.2`, `nvidia-ml-py 13.615.71`, `psutil 7.2.2`, `pytest 9.2.0` |

---

## 3. Cài Đặt Môi Trường (Windows PowerShell)

```powershell
# 1. Tạo và kích hoạt môi trường ảo
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Cài đặt PyTorch CUDA 12.6 (phù hợp GPU NVIDIA) và toàn bộ thư viện khóa phiên bản
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt

# 3. Cài đặt gói cục bộ ở chế độ editable
pip install -e . --no-deps

# 4. Kiểm tra phần cứng & xác nhận GPU CUDA sẵn sàng
.\.venv\Scripts\python.exe scripts/check_environment.py
```

---

## 4. Tải & Chuẩn Bị Dữ Liệu

- **Bộ dữ liệu đã xử lý sạch (không rò rỉ, sẵn `train`/`val`/`test` + `data.yaml`, `11,979` ảnh):**  
  `https://drive.google.com/drive/u/0/folders/15QZNhozZ9G7zw8_CYWXShTeyDvOMzE3z`  
  Giải nén vào `data/processed/fire_smoke/` để chạy trực tiếp các bước huấn luyện, đánh giá và kiểm chứng (hoặc đặt bộ ảnh gốc tại `data/raw/fire&smoke/` nếu muốn chạy lại bước kiểm toán & chia tập).
- **7 video đánh giá thực tế:** Đặt trong `Video_AI/a1_fire/` (`factory1–3.mp4`, `phone1–4.mp4`).

---

## 5. Lệnh Tái Lập Toàn Bộ Kết Quả Đo Lường

Chạy tuần tự từ thư mục gốc dự án (seed cố định `42` trên toàn bộ pipeline):

```powershell
# 1. Kiểm tra môi trường phần cứng/phần mềm
.\.venv\Scripts\python.exe scripts/check_environment.py

# 2. Kiểm toán & chia tập cân bằng không rò rỉ (9,028 Train / 1,488 Val / 1,463 Test)
.\.venv\Scripts\python.exe scripts/prepare_dataset.py --apply-split --dataset-root "C:\project\orbro_techassign\data\raw\fire&smoke" --copy-mode hardlink --group-overrides data/manifests/manual_group_overrides.csv --resolve-val-leakage reallocate_to_train --exclude-missing-labels --balance-val-test --skip-plots

# 3. Tải & xác thực SHA-256 hai mô hình tiền huấn luyện 2 lớp (E01 YOLOv8n, E02 YOLO11s)
.\.venv\Scripts\python.exe scripts/download_models.py

# 4. Đánh giá Baseline & Chọn mô hình trên Validation (1,488 ảnh Val)
.\.venv\Scripts\python.exe scripts/run_baseline.py --split val

# 5. Đo chuẩn tốc độ suy luận FPS, VRAM, GPU Util, CPU, RAM (RTX 3060 vs CPU i5-10400F)
.\.venv\Scripts\python.exe scripts/run_benchmark.py

# 6. Phân tích lỗi FP/FN cho mô hình Baseline E02 trên Validation
.\.venv\Scripts\python.exe scripts/run_failure_analysis.py --split val

# 7. Tinh chỉnh theo miền E03 (YOLO11s, 640px, 30 epochs, batch=16) & đánh giá Val
.\.venv\Scripts\python.exe scripts/run_training.py --confirm-training --imgsz 640 --epochs 30 --batch 16
.\.venv\Scripts\python.exe scripts/run_training.py --eval-only

# 8. Hiệu chỉnh ngưỡng riêng theo lớp E04 trên Validation (fire=0.40, smoke=0.35)
.\.venv\Scripts\python.exe scripts/run_optimization.py

# 9. Phân tích lỗi FP/FN sau tinh chỉnh (E03) để đối chiếu Trước/Sau
.\.venv\Scripts\python.exe scripts/run_failure_analysis.py --experiment-dir results/training/E03_yolo11s_fire_smoke_640/eval_val --split val

# 10. Kiểm chứng cuối cùng 1 lần duy nhất trên tập Frozen Test (1,463 ảnh, ngưỡng khóa từ Val)
.\.venv\Scripts\python.exe scripts/run_frozen_test.py --confirm-frozen-test

# 11. Đánh giá trên 7 video thực tế, xác định phân đoạn, làm mượt nhân quả E05 & xuất 4 video demo
.\.venv\Scripts\python.exe scripts/run_video_evaluation.py --videos-dir Video_AI/a1_fire --ground-truth data/ground_truth/video_events.csv

# 12. Tái lập 4 biểu đồ 300 DPI & xuất báo cáo PDF 2 trang A4 (Tiếng Anh, Tiếng Hàn & Tiếng Việt)
.\.venv\Scripts\python.exe scripts/build_2page_report_assets.py --lang en
.\.venv\Scripts\python.exe scripts/render_2page_pdf.py --lang en
.\.venv\Scripts\python.exe scripts/build_2page_report_assets.py --lang ko
.\.venv\Scripts\python.exe scripts/render_2page_pdf.py --lang ko
.\.venv\Scripts\python.exe scripts/build_2page_report_assets.py --lang vi
.\.venv\Scripts\python.exe scripts/render_2page_pdf.py --lang vi

# 13. Chạy toàn bộ bộ kiểm thử đơn vị (11 tệp, 37 tests)
.\.venv\Scripts\pytest.exe -v
```

---

## 6. Tóm Tắt Kết Quả Đã Xác Thực (`RTX 3060 12 GB`)

| Hạng mục đánh giá | Cấu hình / Điểm vận hành | P | R | F1 | mAP50 | mAP50-95 | Ghi chú |
|---|---|---:|---:|---:|---:|---:|---|
| **Validation (`1,488` ảnh)** | `E02` Baseline (`0.25/0.25`) | 0.4341 | 0.5603 | 0.4892 | 0.4319 | 0.1965 | Chọn `YOLO11s` vượt `E01` (`mAP50=0.3181`) |
| **Validation (`1,488` ảnh)** | `E03` Fine-Tuned (`0.25/0.25`) | 0.8414 | 0.8414 | 0.8414 | **0.8565** | **0.5717** | Giảm `-78.3%` FP, `-63.9%` FN |
| **Validation (`1,488` ảnh)** | **`E04` Per-Class (`0.40/0.35`)** | **0.8764** | 0.8227 | **0.8487** | **0.8565** | **0.5717** | Giảm tổng `-84.1%` FP (`1,133 -> 180`), `0 ms` trễ |
| **Frozen Test (`1,463` ảnh)** | `E02` Baseline (`0.25/0.25`) | 0.4178 | 0.5116 | 0.4600 | 0.4036 | 0.1818 | Chưa từng truy cập khi huấn luyện/chỉnh ngưỡng |
| **Frozen Test (`1,463` ảnh)** | **`E04` Val-Locked (`0.40/0.35`)** | **0.8807** | 0.8061 | **0.8417** | **0.8489** | **0.5871** | Tổng quát hóa sát Val (`-0.0076 mAP50`), `-84.7%` FP |
| **7 Video (`9,239` khung)** | `E02` Single-Frame (`0.25/0.25`) | 0.8844 | 0.7596 | 0.8173 | — | — | `59.06 FPS` model / `35.03 FPS` E2E, `145` Spur FP |
| **7 Video (`9,239` khung)** | **`E05` (`E02 + k_of_n_5_of_10`)** | **0.8976** | **0.7759** | **0.8323** | — | — | `Any-Hazard F1=0.8708`, giảm `-41.4%` Spur FP (`-72.4%` với `consecutive_3`), xóa `100%` FP lửa trên `phone4.mp4` |

- **Kiểm thử tự động:** `.\.venv\Scripts\pytest.exe -v` → **`37/37 passed`** trên 11 tệp kiểm thử.
