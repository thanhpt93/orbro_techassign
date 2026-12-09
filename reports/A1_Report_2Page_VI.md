# Báo Cáo Kỹ Thuật Task A1 — Cải Thiện Phát Hiện Lửa & Khói Trong Video

**Dự án:** `ORBRO-Fire-Smoke-Detection-A1` | **Bài tập:** A1 (ORBRO Vina AI Engineer Assessment) | **Ngày:** `2026-12-09`  
**Thiết bị đo thực tế:** Windows 11 · `Intel Core i5-10400F` (6C/12T) · `15.93 GB` RAM · `NVIDIA GeForce RTX 3060 (12 GB)` · Driver `610.88` · CUDA `12.6` · PyTorch `2.14.1+cu126` · Ultralytics `8.4.117` (`Python 3.14.5`)

> **Tóm tắt kết quả nổi bật:** **`0.8489` mAP50** trên Frozen Test (`2.10×` baseline `E02`) · **`-84.7%` FP** (`1,077 → 165`, `0` nhầm lớp) · **`38.95 / 35.03` FPS E2E** trên `RTX 3060` (`130 MB` VRAM; dự kiến `~75–95` FPS trên `i9-12th + RTX 3080 Ti`) · **`-41.4%` đến `-72.4%`** cụm FP giả trên 7 video thực tế (`E05`, xóa `100%` FP lửa trên `phone4`).

---

## 1. Phân Tích Dữ Liệu & Chống Rò Rỉ

- **Tập ảnh CCTV gán nhãn (`2` lớp `0: fire`, `1: smoke`):** `11,979` cặp ảnh–nhãn hợp lệ (`12,411` boxes: `50.52%` fire / `49.48%` smoke; loại `28` ảnh thiếu nhãn; **`0%` mẫu âm**). Chủ yếu Full HD `1920×1080` (`87.1%`). Kích thước lệch mạnh giữa hai lớp: `fire` nhỏ (trung vị `1.32%` diện tích ảnh; `281` box `< 32² px²`) trong khi `smoke` trải rộng (trung vị `40.0%`, `p95 = 92.7%`).
- **Chống rò rỉ chuỗi khung hình:** Phát hiện `5,390` cặp gần trùng lặp (`dHash <= 3`, độ chính xác cùng camera `98.7%–99.7%`) chéo giữa `Train` và `Val` gốc. Đã gom nguyên tử theo nhóm video + `SHA-256` + `dHash <= 3` thành `3,735` nhóm độc lập và chia sạch **`9,028` Train (`75.4%`) / `1,488` Val (`12.4%`) / `1,463` Frozen Test (`12.2%`)** với **`0` rò rỉ** ([Google Drive](https://drive.google.com/drive/u/0/folders/15QZNhozZ9G7zw8_CYWXShTeyDvOMzE3z)).
- **Bộ 7 video thực tế (`Video_AI/a1_fire/`):** `3` clip CCTV nhà xưởng H.264 `1920×1080@24fps` (`factory1–3`, `31.1s`) + `4` clip điện thoại cầm tay HEVC dọc `1080×1920@30fps` (`phone1–4`, `283.1s`); tổng **`9,239` khung hình (`314.24s`)**, `11` sự kiện GT xác minh trực quan (`data/ground_truth/video_events.csv`).

---

## 2. Phương Pháp Đo, Lựa Chọn Mô Hình & Hiệu Năng Phần Cứng

- **Tiêu chuẩn đo lường:** Cấu hình đồng nhất `640×640`, `batch=1`, `conf=0.25`, `eval_iou=0.50`, `nms_iou=0.70`, `seed=42`; tính `mAP50`/`mAP50-95` chuẩn COCO 101 điểm từ dự đoán thô (`conf >= 0.001`) bằng khớp GT 1-1 theo lớp. Tập **Frozen Test (`1,463` ảnh, `1,511` GT)** khóa cứng toàn bộ quá trình tinh chỉnh/chỉnh ngưỡng và chỉ mở khóa **1 lần duy nhất** (`--confirm-frozen-test`).
- **Lựa chọn mô hình trên Validation sạch (`1,488` ảnh, `1,551` GT):**

| Exp | Mô hình (Nguồn HF) | Tham số / Size | TP / FP / FN | P / R / F1 | mAP50 / mAP50-95 | Model / E2E FPS |
|---|---|---:|---:|---:|---:|---:|
| `E01` | `YOLOv8n` (`rabahdev/fire-smoke-yolov8n`) | `3.01M` / `5.94 MB` | `686 / 971 / 865` | `0.414 / 0.442 / 0.428` | `0.3181 / 0.1580` | `69.08 / 42.53` |
| **`E02`** | **`YOLO11s`** (`leeyunjai/yolo11-firedetect`) | `9.43M` / `18.33 MB` | **`869 / 1,133 / 682`** | **`0.434 / 0.560 / 0.489`** | **`0.4319 / 0.1965`** | `57.70 / 38.95` |

Chọn **`E02` (`YOLO11s`)** nhờ vượt trội toàn diện (`+0.1138 mAP50`, `fire AP50 = 0.4158` vs `0.1463`), chỉ tốn `130 MB` PyTorch reserved VRAM (`1.06%` của `12 GB`), vượt ngưỡng thực `30 FPS`. *(Kho 1 lớp như `TianchenGuan/FireSmockDetect-models` bị loại trước đánh giá).*

![Hình 1: Tiến trình cải thiện độ chính xác trên Val/Frozen Test và hiệu năng phần cứng YOLO11s](figures_2page/fig1_accuracy_and_benchmark.png)

- **Số liệu đo phần cứng (`scripts/run_benchmark.py`, `CUDA sync + pynvml + psutil`):** `RTX 3060` ảnh tĩnh đạt `17.33 ms` model (`57.70 FPS`) / `25.67 ms` E2E (`38.95 FPS`), VRAM `83.9 / 130.0 MB`, GPU Util `36.7%`, `60.0°C`, `59.5 W`, RAM `1.44 GB`; trên 7 video đạt `35.03 FPS` E2E (`162 MB` VRAM, `37.2%` Util, `52.3 W`); CPU `i5-10400F` đạt `8.47 FPS` E2E (`83.9%` CPU).
- **Căn cứ ước tính `i9-12th + RTX 3080 Ti`:** `RTX 3080 Ti` có nhân CUDA gấp `2.86×` (`10,240` vs `3,584`) và băng thông gấp `2.53×` (`912` vs `360 GB/s`); với `batch=1` tại `640px`, hệ số tăng tốc thực tế `~1.9×–2.3×` (`~7.4–9.1 ms`, `~110–135 FPS` model); kết hợp `i9-12th` giảm giải mã CPU từ `~7.8 ms` xuống `~3.5–4.5 ms` → đạt **`~75–95 FPS` E2E**.

---

## 3. Phân Tích Lỗi `E02 → E03/E04` & Chiến Lược Cải Thiện

![Hình 2: Giảm Báo động giả (FP) và Bỏ sót (FN) theo nguyên nhân gốc trên Validation](figures_2page/fig2_failure_reduction.png)

- **Chẩn đoán lỗi & hiệu quả trên CCTV:** Lệch khung định vị (`533` FP / `323` FN) và nhiễu nền/ánh sáng chiếm ưu thế trên `E02`, trong đó `50.2%` FP nằm ở dải tin cậy `[0.25, 0.40)`. Sau `E03 + E04`, trên **Frozen Test (`1,463` ảnh, `1,511` GT)**: `E02` (`773 TP / 1,077 FP / 738 FN`, `F1=0.4600`, `mAP50=0.4036`) → `E03` (`1,244 / 236 / 267`, `F1=0.8318`, `mAP50=0.8489`, `mAP50-95=0.5871`) → **`E04` Val-Locked `0.40/0.35`** (`1,218 / 165 / 293`, **`P=0.8807, R=0.8061, F1=0.8417`**, giảm **`-84.7%` FP**, `0` nhầm lớp). Chênh lệch Val→Test chỉ `-0.0076 mAP50` (`0.8565 → 0.8489`). Tuy nhiên nhóm **lửa siêu nhỏ `< 32² px²`** (`51` box Test) vẫn đạt **`0/51` TP** ở `640px` (nhóm `32²–96² px²` tăng `2.8×` `mAP50`).

| Phương pháp cải thiện | Chi phí & Độ trễ chạy | Thời gian thực hiện | Hiệu quả thực tế đạt được |
|---|---|---|---|
| **`E03` — Tinh chỉnh miền** *(Fine-Tuning)* | GPU cục bộ (`4.36 GB` VRAM), `0` phí nhãn, **`0 ms`** trễ | `74.69 phút` (`30` ep, `batch=16`, `AdamW`) | **Chính (CCTV):** `mAP50` `0.4036 → 0.8489` (Test), `-78.3%` FP & `-63.9%` FN (Val), `-96.5%` FP đèn |
| **`E04` — Chỉnh ngưỡng theo lớp** *(Val-only)* | **~0** (lọc vô hướng hậu xử lý, **`0 ms`** trễ) | `< 1 phút` (`289` cặp trên Val) | **Bổ trợ:** Chốt `fire=0.40 / smoke=0.35`, cắt thêm `-30.1%` FP trên Test (`236 → 165`), `F1 = 0.8417` |
| **`E05` — Làm mượt nhân quả** *(Temporal)* | **~0** (`k-of-n 5/10` + hysteresis `0.20` + cooldown `5s`) | `< 1 phút` (`9,239` khung hình) | **Video:** Nâng `Frame F1` `0.8173 → 0.8323`, cắt `-41.4%` đến `-72.4%` cụm FP giả, xóa `100%` FP lửa `phone4` |

---

## 4. Đánh Giá Trên 7 Video Thực Tế (`Video_AI/a1_fire`) & Làm Mượt Thời Gian (`E05`)

| Cấu hình (`9,239` khung, `11` sự kiện GT) | Frame P | Frame R | Frame F1 | Neg FP (`FPR`) | Spurious FP Segs | Tổng Segs | Onset Delay | Any-Hazard F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `E02_baseline_single_frame` (`0.25/0.25`) | 0.8844 | 0.7596 | 0.8173 | 875 (`9.06%`) | 145 | 676 | 4.67s | 0.8588 |
| `E05_E02_consecutive_3` | **0.8984** | 0.6982 | 0.7857 | **696 (`7.20%`)** | **40 (`-72.4%`)** | **264 (`-60.9%`)** | 5.43s | 0.8228 |
| **`E05_E02_k_of_n_5_of_10`** *(Chọn)* | 0.8976 | **0.7759** | **0.8323** | 780 (`8.07%`) | 85 (`-41.4%`) | 466 | 5.43s | **0.8708** |
| `E04_finetuned_single_frame` (`0.40/0.35`) | 0.7166 | 0.0510 | 0.0953 | 178 (`1.84%`) | 7 | 105 | 1.08s | 0.1054 |

![Hình 3: Biểu đồ dòng thời gian phát hiện phân đoạn lửa và khói trên 7 video thực tế](figures_2page/fig3_video_timelines.png)

- **Phân đoạn tiêu biểu (`E05` vs GT):** `factory1` (`fire 4.29–8.04s`, `smoke 5.50–8.04s`, `0` FP sạch), `factory2` (`smoke 2.96–8.04s`, `fire 4.42–8.04s`, `0` FP sạch), `factory3` (`smoke 11.96–15.04s` — xóa sạch `12` khung FP khói `0–1.2s`; `fire 4.54–15.04s` gồm FP áo phản quang cam), `phone1–3` (`E05` bám sát `97.5%` lửa trên `phone1`, `E04` tụt mạnh Recall), `phone4` (`fire = None` — xóa `100%` `8` cụm FP lửa `9.34–13.54s`, bắt `smoke 0.17–26.60s`).

---

## 5. Minh Họa Trực Quan Trường Hợp Lỗi & Hiệu Quả Cải Thiện

![Hình 4: Bằng chứng trực quan thực tế trên video — FP PPE, E05 lọc FP trên factory3/phone4, và lệch miền OOD trên phone1](figures_2page/fig4_visual_cases.png)

---

## 6. Hạn Chế Chính & Lộ Trình Cải Thiện Tiếp Theo

1. **Lệch miền OOD / quên thảm khốc (`phone1–3`):** Tinh chỉnh đơn miền CCTV giúp `mAP50 = 0.8489` trên Frozen Test nhưng giảm mạnh Recall trên video dọc cận cảnh ngoài trời (`E04 Frame R = 0.0510`). → *Giải pháp:* Tinh chỉnh hỗn hợp đa miền (`30%` D-Fire/cận cảnh + `70%` CCTV), `lr0 <= 0.001` hoặc đóng băng một phần backbone.
2. **Thiếu mẫu âm công nghiệp khó (`0%` negative samples):** Gây báo động giả áo phản quang cam (`factory3`) và vệt sơn vàng (`phone3`). → *Giải pháp:* Bổ sung `10–20%` ảnh nền sạch chứa PPE cam/vàng, đèn xưởng và tia hàn.
3. **Lửa siêu nhỏ (`< 32² px²`, `0/51` TP ở `640px`):** → *Giải pháp:* Huấn luyện ở `imgsz = 960` hoặc chạy suy luận chia ô (`SAHI`) cho camera giám sát góc rộng.
4. **Nhất quán nhãn khói `_FL_` & tối ưu sản xuất:** Gán bổ sung nhãn `smoke` cho clip `_FL_` (tránh ức chế khói đen khi có lửa), thay trọng số nền có giấy phép thương mại rõ ràng, và xuất **TensorRT FP16 + giải mã NVDEC** (giải mã CPU hiện chiếm `~30–40%` độ trễ E2E).

> **Tài liệu đính kèm:** Báo cáo đầy đủ (`reports/A1_Report_VI.md`), hướng dẫn tái lập (`README.md`), nhật ký & đánh giá AI (`reports/AI_Usage_Log.md`, `reports/AI_Retrospective.md`), nguồn trích dẫn (`reports/References.md`), `4` video demo đối chiếu (`results/demo_videos/*_compare_E02_vs_E05.mp4`), và `37/37` unit tests (`pytest`).
