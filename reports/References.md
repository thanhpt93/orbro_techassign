# References

All URLs, commit revisions, licenses, and SHA-256 checksums below were verified programmatically on 2026-12-08.

## 1. Dataset Source
- **Fire & Smoke Labeled Dataset (Google Drive):** https://drive.google.com/drive/folders/1ObnuboLtKU0I5c7zqMrXNqON2mX6wmQx  
  *Access date:* 2026-12-08 | *Local audit:* `12,007` raw images (`10,784` Train, `1,223` Val); structured CCTV clip naming (`XXXX_{FL|SM}_{SITE}_FFFFF.jpg`) + custom indoor CCTV (`Inf0_*`, `frame_*`). License not explicitly distributed inside the local archive.

## 2. Verified 2-Class Pretrained Candidate Models (Phase 04)
- **Candidate 1 (`E01`, YOLOv8n Fire/Smoke):** https://huggingface.co/rabahdev/fire-smoke-yolov8n  
  *Access date:* 2026-12-08 | *Checkpoint:* `best.pt` (`5.941 MB`, `3,011,238` params) | *Revision:* `13017fe8af477c25f5298d168e2dfede4b000753` | *SHA-256:* `b91633799ceb052c814b4f8b77a37efc9a40f002d528df97d74463585fa4f28f` | *License:* `agpl-3.0` | *Published training data:* D-Fire (`14,122` train / `3,099` val / `4,306` test, `640x640`) | *Raw classes:* `{0: smoke, 1: fire}` (normalized to `{0: fire, 1: smoke}`).
- **Candidate 2 (`E02`, YOLO11s Fire/Smoke — Verified 2-Class YOLO11 Candidate):** https://huggingface.co/leeyunjai/yolo11-firedetect  
  *Access date:* 2026-12-08 | *Checkpoint:* `firedetect-11s.pt` (`18.332 MB`, `9,428,566` params) | *Revision:* `090608b499d19a6e732f9420cfe1d30b37c6ce38` | *SHA-256:* `3009bc8cdc81d879ca3e48ca8c37f6cb9bffa505a3ef474247a73a38fa81d0bf` | *License:* Not specified in model card (derivative of Ultralytics YOLO11) | *Raw classes:* `{0: Fire, 1: Smoke}` (normalized to `{0: fire, 1: smoke}`).

### Screened-Out Repositories (Excluded Prior to Evaluation)
- **TianchenGuan/FireSmockDetect-models:** https://huggingface.co/TianchenGuan/FireSmockDetect-models  
  *Access date:* 2026-12-08 | *Revision:* `72fa71650cdaced5b9fd712e7df8a0ff4dc846ec` | *Exclusion reason:* All three checkpoints (`expB_y11s_deployed.pt`, `v5bA_y11m_best.pt`, `v6A_y11n/v6A_y11n_best.pt`) are single-class (`{0: smoke}`) wildfire detectors lacking the `fire` class.
- **touati-kamel/fire_detection_model_yolov11n:** https://huggingface.co/touati-kamel/fire_detection_model_yolov11n  
  *Access date:* 2026-12-08 | *Revision:* `2f1f5464c0` | *Exclusion reason:* Non-standard 5-class schema (`{0: fire-smoke, 1: fog, 2: sol, 3: fire, 4: factory-smoke}`) without a clean canonical `smoke` class, `0` downloads, and no model card documentation.

## 3. Frameworks & Libraries
- **Ultralytics YOLO (`8.4.117`):** https://docs.ultralytics.com/  
  *Access date:* 2026-12-08 | *License:* AGPL-3.0 / Enterprise.
- **PyTorch (`2.14.1+cu126`) & Torchvision (`0.29.1+cu126`):** https://pytorch.org/docs/stable/  
  *Access date:* 2026-12-08 | *License:* BSD-3-Clause.
- **Hugging Face Hub (`2.6.0`):** https://huggingface.co/docs/huggingface_hub/  
  *Access date:* 2026-12-08 | *License:* Apache-2.0.
- **OpenCV (`5.0.0`):** https://docs.opencv.org/  
  *Access date:* 2026-12-08 | *License:* Apache-2.0.
- **NVIDIA Management Library (`nvidia-ml-py 13.615.71`):** https://pypi.org/project/nvidia-ml-py/  
  *Access date:* 2026-12-08 | *License:* BSD-3-Clause.
- **psutil (`7.2.2`):** https://psutil.readthedocs.io/  
  *Access date:* 2026-12-08 | *License:* BSD-3-Clause.
- **pytest (`9.2.0`):** https://docs.pytest.org/  
  *Access date:* 2026-12-08 | *License:* MIT.

## 4. Evaluation Methodology
- **COCO Object Detection Evaluation Metrics (object size thresholds: small < 32^2, medium < 96^2, large >= 96^2 px^2; 101-point AP interpolation):** https://cocodataset.org/#detection-eval  
  *Access date:* 2026-12-08.
