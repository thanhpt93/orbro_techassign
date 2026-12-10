# References

All URLs, commit revisions, licenses, and SHA-256 checksums below were directly inspected and verified during project execution (`2026-12-08` – `2026-12-09`).

---

## 1. Training Dataset & Evaluation Videos

- **Leakage-Free Cleaned Fire & Smoke Dataset (Google Drive — `train`/`val`/`test`):** https://drive.google.com/drive/u/0/folders/15QZNhozZ9G7zw8_CYWXShTeyDvOMzE3z  
  *Accessed / Published:* `2026-12-09` | *Size:* `9,028` Train / `1,488` Val / `1,463` Frozen Test (`~4.30 GiB`), verified `0` leakage across video groups, `SHA-256`, and `dHash <= 3`.
- **7 Real-World Evaluation Videos Provided by the Task (`Video_AI/a1_fire/`):** `factory1.mp4`, `factory2.mp4`, `factory3.mp4` (H.264 `1920×1080`, `24 fps`) and `phone1.mp4`, `phone2.mp4`, `phone3.mp4`, `phone4.mp4` (HEVC `1080×1920`, `30 fps`); total `9,239` frames / `314.24 s`. *GT Verification Date (`data/ground_truth/video_events.csv`):* `2026-12-09`.

---

## 2. Verified Pretrained Models (2-Class `fire` + `smoke`)

- **Candidate 1 (`E01` — YOLOv8n Fire/Smoke):** https://huggingface.co/rabahdev/fire-smoke-yolov8n  
  *Accessed:* `2026-12-08` | *Checkpoint:* `best.pt` (`5.941 MB`, `3,011,238` parameters) | *Revision:* `13017fe8af477c25f5298d168e2dfede4b000753` | *SHA-256:* `b91633799ceb052c814b4f8b77a37efc9a40f002d528df97d74463585fa4f28f` | *License:* `agpl-3.0` | *Declared Training Dataset:* D-Fire (`14,122` train / `3,099` val / `4,306` test, `640×640`) | *Class Mapping:* `{0: smoke, 1: fire}` → `{0: fire, 1: smoke}`.
- **Candidate 2 (`E02` — YOLO11s Fire/Smoke, Selected Baseline Model):** https://huggingface.co/leeyunjai/yolo11-firedetect  
  *Accessed:* `2026-12-08` | *Checkpoint:* `firedetect-11s.pt` (`18.332 MB`, `9,428,566` parameters) | *Revision:* `090608b499d19a6e732f9420cfe1d30b37c6ce38` | *SHA-256:* `3009bc8cdc81d879ca3e48ca8c37f6cb9bffa505a3ef474247a73a38fa81d0bf` | *License:* Not explicitly stated in the model card (inherits Ultralytics YOLO11 architecture) | *Class Mapping:* `{0: Fire, 1: Smoke}` → `{0: fire, 1: smoke}`.

---

## 3. Frameworks & Software Libraries (Exact Versions Installed in `.venv`)

- **Ultralytics YOLO (`8.4.117`):** https://docs.ultralytics.com/  
  *Accessed:* `2026-12-08` | *License:* AGPL-3.0 / Enterprise.
- **PyTorch (`2.14.1+cu126`) & Torchvision (`0.29.1+cu126`):** https://pytorch.org/docs/stable/  
  *Accessed:* `2026-12-08` | *License:* BSD-3-Clause.
- **Hugging Face Hub (`2.6.0`):** https://huggingface.co/docs/huggingface_hub/  
  *Accessed:* `2026-12-08` | *License:* Apache-2.0.
- **OpenCV (`5.0.0`):** https://docs.opencv.org/  
  *Accessed:* `2026-12-08` | *License:* Apache-2.0.
- **NumPy (`2.5.4`) & Pandas (`3.1.2`):** https://numpy.org/doc/ · https://pandas.pydata.org/docs/  
  *Accessed:* `2026-12-08` | *License:* BSD-3-Clause.
- **Matplotlib (`3.11.2`) & Pillow (`13.0.0`):** https://matplotlib.org/stable/ · https://pillow.readthedocs.io/  
  *Accessed:* `2026-12-08` | *License:* PSF / MIT-CMU.
- **NVIDIA Management Library (`nvidia-ml-py 13.615.71`):** https://pypi.org/project/nvidia-ml-py/  
  *Accessed:* `2026-12-08` | *License:* BSD-3-Clause.
- **psutil (`7.2.2`):** https://psutil.readthedocs.io/  
  *Accessed:* `2026-12-08` | *License:* BSD-3-Clause.
- **pytest (`9.2.0`):** https://docs.pytest.org/  
  *Accessed:* `2026-12-08` | *License:* MIT.

---

## 4. Evaluation Methodology & Hardware Specification References

- **COCO Object Detection Evaluation (size thresholds `small < 32²`, `medium < 96²`, `large >= 96² px²`; 101-point AP interpolation):** https://cocodataset.org/#detection-eval  
  *Accessed:* `2026-12-08`.
- **NVIDIA GeForce RTX 30 Series Architecture Specifications (RTX 3060 12 GB vs RTX 3080 Ti 12 GB — analytical projection basis for Section 6.2):** https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/compare/  
  *Accessed:* `2026-12-09` (comparing `3,584` vs `10,240` CUDA cores and `360 GB/s` vs `912 GB/s` memory bandwidth).
- **Intel Core 10th-Gen & 12th-Gen CPU Specifications (`i5-10400F` vs `i9-12900K/12900` — CPU JPEG/video decode latency projection basis for Section 6.2):** https://ark.intel.com/  
  *Accessed:* `2026-12-09`.
