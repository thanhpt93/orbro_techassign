# 참고 문헌 및 출처 목록 (References)

아래의 모든 URL, 커밋 리비전, 라이선스 및 SHA-256 해시값은 과제 수행 기간(`2026-12-08` – `2026-12-09`) 동안 직접 확인 및 검증되었다.

---

## 1. 학습 데이터셋 및 평가 영상

- **데이터 누수 차단 클린 Fire & Smoke 데이터셋 (Google Drive — `train`/`val`/`test`):** https://drive.google.com/drive/u/0/folders/15QZNhozZ9G7zw8_CYWXShTeyDvOMzE3z  
  *접근 / 공개일:* `2026-12-09` | *규모:* `9,028` Train / `1,488` Val / `1,463` Frozen Test (`~4.30 GiB`), 영상 그룹·`SHA-256`·`dHash <= 3` 기준 누수 `0`건 검증.
- **과제 제공 실제 평가 영상 7개 (`Video_AI/a1_fire/`):** `factory1.mp4`, `factory2.mp4`, `factory3.mp4` (H.264 `1920×1080`, `24 fps`) 및 `phone1.mp4`, `phone2.mp4`, `phone3.mp4`, `phone4.mp4` (HEVC `1080×1920`, `30 fps`); 총 `9,239`프레임 / `314.24초`. *GT 검증일 (`data/ground_truth/video_events.csv`):* `2026-12-09`.

---

## 2. 검증된 사전학습 모델 (2클래스 `fire` + `smoke`)

- **후보 1 (`E01` — YOLOv8n Fire/Smoke):** https://huggingface.co/rabahdev/fire-smoke-yolov8n  
  *접근일:* `2026-12-08` | *체크포인트:* `best.pt` (`5.941 MB`, 파라미터 `3,011,238`개) | *리비전:* `13017fe8af477c25f5298d168e2dfede4b000753` | *SHA-256:* `b91633799ceb052c814b4f8b77a37efc9a40f002d528df97d74463585fa4f28f` | *라이선스:* `agpl-3.0` | *공개 학습 데이터셋:* D-Fire (`14,122` train / `3,099` val / `4,306` test, `640×640`) | *클래스 매핑:* `{0: smoke, 1: fire}` → `{0: fire, 1: smoke}`.
- **후보 2 (`E02` — YOLO11s Fire/Smoke, 선정된 베이스라인 모델):** https://huggingface.co/leeyunjai/yolo11-firedetect  
  *접근일:* `2026-12-08` | *체크포인트:* `firedetect-11s.pt` (`18.332 MB`, 파라미터 `9,428,566`개) | *리비전:* `090608b499d19a6e732f9420cfe1d30b37c6ce38` | *SHA-256:* `3009bc8cdc81d879ca3e48ca8c37f6cb9bffa505a3ef474247a73a38fa81d0bf` | *라이선스:* 모델 카드에 미명시 (Ultralytics YOLO11 아키텍처 기반) | *클래스 매핑:* `{0: Fire, 1: Smoke}` → `{0: fire, 1: smoke}`.

---

## 3. 프레임워크 및 소프트웨어 라이브러리 (`.venv` 실제 설치 버전)

- **Ultralytics YOLO (`8.4.117`):** https://docs.ultralytics.com/  
  *접근일:* `2026-12-08` | *라이선스:* AGPL-3.0 / Enterprise.
- **PyTorch (`2.14.1+cu126`) & Torchvision (`0.29.1+cu126`):** https://pytorch.org/docs/stable/  
  *접근일:* `2026-12-08` | *라이선스:* BSD-3-Clause.
- **Hugging Face Hub (`2.6.0`):** https://huggingface.co/docs/huggingface_hub/  
  *접근일:* `2026-12-08` | *라이선스:* Apache-2.0.
- **OpenCV (`5.0.0`):** https://docs.opencv.org/  
  *접근일:* `2026-12-08` | *라이선스:* Apache-2.0.
- **NumPy (`2.5.4`) & Pandas (`3.1.2`):** https://numpy.org/doc/ · https://pandas.pydata.org/docs/  
  *접근일:* `2026-12-08` | *라이선스:* BSD-3-Clause.
- **Matplotlib (`3.11.2`) & Pillow (`13.0.0`):** https://matplotlib.org/stable/ · https://pillow.readthedocs.io/  
  *접근일:* `2026-12-08` | *라이선스:* PSF / MIT-CMU.
- **NVIDIA Management Library (`nvidia-ml-py 13.615.71`):** https://pypi.org/project/nvidia-ml-py/  
  *접근일:* `2026-12-08` | *라이선스:* BSD-3-Clause.
- **psutil (`7.2.2`):** https://psutil.readthedocs.io/  
  *접근일:* `2026-12-08` | *라이선스:* BSD-3-Clause.
- **pytest (`9.2.0`):** https://docs.pytest.org/  
  *접근일:* `2026-12-08` | *라이선스:* MIT.

---

## 4. 평가 방법론 및 참조 하드웨어 사양

- **COCO Object Detection Evaluation (객체 크기 기준 `small < 32²`, `medium < 96²`, `large >= 96² px²`; 101-point AP 보간):** https://cocodataset.org/#detection-eval  
  *접근일:* `2026-12-08`.
- **NVIDIA GeForce RTX 30 시리즈 아키텍처 사양 (RTX 3060 12 GB vs RTX 3080 Ti 12 GB — 6.2절 분석 추정 근거):** https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/compare/  
  *접근일:* `2026-12-09` (CUDA 코어 `3,584` vs `10,240`, 메모리 대역폭 `360 GB/s` vs `912 GB/s` 비교).
- **Intel Core 10세대 및 12세대 CPU 사양 (`i5-10400F` vs `i9-12900K/12900` — 6.2절 CPU JPEG/영상 디코딩 추정 근거):** https://ark.intel.com/  
  *접근일:* `2026-12-09`.
