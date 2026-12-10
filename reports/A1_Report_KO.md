# Task A1 상세 기술 보고서 — 영상 기반 화재 및 연기 탐지

**프로젝트:** `ORBRO-Fire-Smoke-Detection-A1`  
**평가 과제:** ORBRO Vina AI Engineer 기술 과제 (Task A1)  
**보고서 상태:** **전체 완료 (Phase 01–09 및 최종 1회 Frozen Test 검증)** (`NVIDIA GeForce RTX 3060 (12 GB)` 실측): 데이터 누수 없는 클린 Validation(`1,488`장), **Frozen Test (`1,463`장)** 단 1회 독립 검증, 그리고 **실제 영상 7개 (`Video_AI/a1_fire`, `9,239`프레임)** 대상 인과적 시간 평활화(`E05`) 평가 완료.  
**최종 업데이트:** `2026-12-09` (Frozen Test `1,463`장은 Validation에서 고정된 임계값으로 마지막에 단 1회만 잠금 해제되었으며, Test 기반 재튜닝은 일절 수행하지 않음.)

---

## 1. 목표

엄격한 재현성(reproducibility), 데이터 누수 제로(zero data leakage), 그리고 로컬 실측 하드웨어 제약 조건 하에서 실제 감시 영상 기반 화재·연기 탐지 시스템의 성능을 측정·분석·개선한다. 핵심 실무 목표는 소형 초기 화염/불꽃의 조기 탐지, 연속 영상 스트림에서의 오경보(false alarms) 억제, 그리고 실제 실행 결과에만 근거한 투명한 개선 전/후(Before/After) 정량 트레이드오프 보고이다.

---

## 2. 데이터셋 개요 및 접근

### 2.1 데이터셋 소개

본 데이터셋은 **개인 연구·개발 목적**으로 **직접 수집 및 수동 라벨링한 화재·연기 감시 데이터셋**으로, 실제 감시 영상 환경에서 화재·연기 탐지 모델의 벤치마킹, 오류 진단 및 성능 개선을 위해 구축되었다. Google Drive에 공개된 패키지에는 다양한 실내외 카메라 장면에서 수집된 **`11,979`장의 검증·라벨링 완료 JPEG 프레임**(**`9,028` Train**, **`1,488` Val**, **`1,463` Test**)과 표준 2클래스 YOLO 형식(`0: fire`, `1: smoke`)의 **`12,411`개 바운딩 박스**가 포함되어 있다.

### 2.2 데이터 다운로드 링크 및 전처리 디렉터리 구조

- **Google Drive 다운로드 링크 (`train` / `val` / `test` 분할 완료):** [Google Drive — 전처리 완료 `fire_smoke` 데이터셋](https://drive.google.com/drive/u/0/folders/15QZNhozZ9G7zw8_CYWXShTeyDvOMzE3z) (`https://drive.google.com/drive/u/0/folders/15QZNhozZ9G7zw8_CYWXShTeyDvOMzE3z`)

```text
fire_smoke/
├── data.yaml          # YOLO 설정 (nc: 2 -> 0: fire, 1: smoke)
├── train/             # 9,028장 이미지 + 9,028개 라벨 (~3.27 GiB / 3.52 GB, 75.37%)
│   ├── images/
│   └── labels/
├── val/               # 1,488장 이미지 + 1,488개 라벨 (~0.48 GiB / 0.52 GB, 12.42%)
│   ├── images/
│   └── labels/
└── test/              # 1,463장 이미지 + 1,463개 라벨 (~0.54 GiB / 0.58 GB, 12.21%)
    ├── images/
    └── labels/
```

- **전처리 완료 총 용량:** 검증된 이미지–라벨 쌍 `11,979`개 (`~4.30 GiB` / `4.61 GB`).

### 2.3 데이터 특성 및 데이터 누수(Leakage) 방지

- **클래스 분포 및 라벨 밀도:** 전체 `12,411`개 박스는 `fire` (`6,270`개 — `50.52%`)와 `smoke` (`6,141`개 — `49.48%`)로 균형을 이루며, 이미지당 평균 `1.03`개(`max = 7`)이다. 클린 분할 후 3개 세트의 분포는 `train` (`4,846` fire / `4,503` smoke), `val` (`642` / `909`), `test` (`782` / `729`)이다.
- **해상도 및 크기 비대칭:** 대부분 Full HD `1920×1080` (`87.1%` — `10,462`장)이며, 나머지는 `2688×1520` (`6.7%`)과 `1280×720` (`6.1%`)이다. 두 클래스 간 크기 차이가 뚜렷하다: **`fire`는 소형**인 반면(프레임 면적 중앙값 `1.32%`; `fire` 박스의 `41.2%`가 프레임 면적 `1%` 미만이며 `< 32×32 px` 초소형 박스 `281`개 포함), **`smoke`는 광범위**하다(중앙값 `40.0%`, `p95 = 92.7%`).
- **부정 샘플 및 데이터 정제:** 데이터셋에는 **부정 샘플이 `0%`**(화재·연기가 없는 정상 배경 프레임 `0`장)이며 손상 이미지는 `0`장이다. 원본에서 라벨 파일이 누락된 `28`장을 제외했다(`12,007 -> 11,979` 유효 쌍).
- **연속 프레임 누수 차단:** CCTV 영상 시퀀스에서 추출된 이미지 특성상, 원본 분할 감사에서 원본 `Train`과 `Val` 사이에 걸친 근접 중복 `5,390`쌍(`dHash <= 3`)이 발견되었다. 전체 데이터를 영상/카메라 그룹 + `SHA-256` + `dHash <= 3` 기준으로 `3,735`개 독립 클러스터(`2,815` Train / `465` Val / `455` Test)로 원자적 묶음 처리하여 모든 분할 쌍 간 **누수 `0`건**을 검증하고 Frozen Test(`1,463`장)를 잠금 고정했다.

---

## 3. 모델 선정 (Model Selection)

사전학습 화재·연기 탐지 후보 모델들은 Hugging Face Hub를 통해 자동 검증(`scripts/download_models.py`)되었으며, **검증된 2클래스 객체 탐지 체크포인트(`fire` + `smoke`)**만 엄격히 필터링하여 프로젝트 표준 클래스 매핑 `{0: fire, 1: smoke}`으로 정규화한 뒤, `NVIDIA GeForce RTX 3060 (12 GB)` 환경에서 `scripts/run_baseline.py --split val`로 **균형 클린 Validation (`1,488`장, `1,551` GT 박스)**에서 독립 평가했다. **Frozen Test (`1,463`장)에는 일절 접근하지 않았다.** 전체 출처 메타데이터 및 비교 결과는 `results/baseline/model_metadata.json`, `results/baseline/model_comparison.csv`, `results/baseline/model_selection.md`에 저장되어 있다.

### 3.1 선정된 두 후보 모델

경량 YOLO 2개 세대(**YOLOv8** 및 **YOLO11**)를 대표하는 **2클래스(`fire` + `smoke`) 사전학습 객체 탐지 모델 2종**을 선정하여 Validation에서 공정 비교했다:

| Exp | Model ID | 아키텍처 | Hugging Face 저장소 | 체크포인트 | 리비전(축약) | 크기 (MB) | 파라미터 | 원본 라벨 -> 표준화 | 라이선스 |
|---|---|---|---|---|---|---:|---:|---|---|
| `E01` | `yolov8n_fire_smoke` | YOLOv8n | `rabahdev/fire-smoke-yolov8n` | `best.pt` | `13017fe8af` | 5.941 | 3,011,238 | `{0: smoke, 1: fire}` -> `{0: 1, 1: 0}` | `agpl-3.0` |
| `E02` | `yolo11s_fire_smoke` | YOLO11s | `leeyunjai/yolo11-firedetect` | `firedetect-11s.pt` | `090608b499` | 18.332 | 9,428,566 | `{0: Fire, 1: Smoke}` -> `{0: 0, 1: 1}` | 모델 카드에 미명시 |

### 3.2 클린 Validation 정확도 및 추론 속도 비교 (`1,488`장, `1,551` GT 박스, `RTX 3060 cuda:0`, `640x640`, `batch=1`, `conf=0.25`, `eval_iou=0.50`, `nms_iou=0.70`)

| Exp | 모델 | TP | FP | FN | P | R | F1 | mAP50 | mAP50-95 | Model (ms / FPS) | E2E (ms / FPS) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E01` | `yolov8n_fire_smoke` (YOLOv8n) | 686 | **971** | 865 | 0.4140 | 0.4423 | 0.4277 | 0.3181 | 0.1580 | **14.48 ms / 69.08** | **23.51 ms / 42.53** |
| `E02` | `yolo11s_fire_smoke` (YOLO11s) | **869** | 1,133 | **682** | **0.4341** | **0.5603** | **0.4892** | **0.4319** | **0.1965** | 17.33 ms / 57.70 | 25.67 ms / 38.95 |

### 3.3 베이스라인 모델 선정

- **선정된 베이스라인 모델:** **`yolo11s_fire_smoke` (`YOLO11s`, `E02`, `leeyunjai/yolo11-firedetect/firedetect-11s.pt`)**.
- **선정 근거 (Validation 기준):**
  1. **전 핵심 정확도 지표 우위:** 확장된 `1,488`장 Validation에서 `E02`는 임계값 무관 지표 및 동작점 지표 **전체**에서 `E01`을 앞섰다(`mAP50 = 0.4319` vs `0.3181`, `mAP50-95 = 0.1965` vs `0.1580`, `F1 = 0.4892` vs `0.4277`, `P = 0.4341` vs `0.4140`, `R = 0.5603` vs `0.4423`). 특히 `fire` 클래스의 제로샷 일반화 성능이 뚜렷하게 우수했다(`fire AP50 = 0.4158` vs `0.1463`).
  2. **경량 배포 자원 및 충분한 연산 여유:** `9.43M` 파라미터(`18.33 MB`)로 PyTorch reserved VRAM을 단 `130.0 MB`(`RTX 3060` `12 GB` 중 `1.06%`)만 사용하며, 평균 GPU 사용률 `36.68%` (`59.5 W`)에서 모델 단독 `57.70 FPS`(End-to-End `38.95 FPS`)를 유지한다.

---

## 4. 평가 방법론 (Evaluation Methodology)

| 항목 | 설정 및 핵심 원칙 |
|---|---|
| **객체 단위 (이미지)** | `640x640`, `batch=1`, `conf=0.25`(기본), `eval_iou=0.50`, `nms_iou=0.70`, `seed=42`; 원시 예측(`conf=0.001`)을 저장하여 COCO 101-point 표준 `mAP50`, `mAP50-95`(클래스별 1:1 GT 매칭)를 산출. 8개 지표 전체 보고: **`TP`, `FP`, `FN`, `P`, `R`, `F1`, `mAP50`, `mAP50-95`**. |
| **하드웨어 벤치마크** | `640x640`, `batch=1`, `conf=0.25`, 시각화 비활성화; `torch.cuda.synchronize()` 동기화, 워밍업 제외(`50` GPU / `10` CPU), `3`회 반복 측정(`3×100` GPU, `3×30` CPU). `Model-Only`와 `End-to-End`(1080p JPEG 디코딩 포함)를 분리하고 `pynvml`·`psutil`로 VRAM/GPU/CPU 기록. |
| **데이터셋 거버넌스** | 모델 선정, 오류 분석, 미세조정(`E03`), 임계값 최적화(`E04`, `0.10–0.90`, 간격 `0.05`)는 **Train/Val 전용**. **Frozen Test (`1,463`장)**는 잠금 유지 후 `--confirm-frozen-test`로 마지막에 단 1회만 해제. |
| **이벤트 단위 (영상)** | 실제 영상 7개(`Video_AI/a1_fire`, `9,239`프레임)를 시각 검증된 구간 GT(`data/ground_truth/video_events.csv`, `11`건)와 대조 평가; **순수 인과적(causal)** 시간 평활화(`consecutive_3`, `2-of-3`, `3-of-5`, `5-of-10`, 하한 히스테리시스 `0.20`, 쿨다운 `5.0s`, 영상별 상태 초기화)를 적용하고 `Frame P/R/F1`, `Spurious FP`, `Onset Delay`, `Video FPS/VRAM`을 분리 보고. |

---

## 5. 하드웨어 및 소프트웨어 환경

`scripts/check_environment.py`로 실측 기록 (`results/environment/environment.json`, 측정 시각 `2026-12-08T13:37:35Z`):

| 구성 요소 | 실측값 (검증된 RTX 3060 워크스테이션) |
|---|---|
| 운영체제 | Windows 11 (`Windows-11-10.0.26100-SP0`, AMD64) |
| CPU | Intel(R) Core(TM) i5-10400F CPU @ 2.90GHz (물리 6코어 / 12스레드) |
| 시스템 RAM | `15.93 GB` (`17,100,914,688` bytes) |
| GPU | `NVIDIA GeForce RTX 3060` (**`12.0 GB` / `12,288 MiB` VRAM**, WDDM) |
| NVIDIA 드라이버 / CUDA 드라이버 | `610.88` / `13.3` (NVML 백엔드: `pynvml`) |
| Python 환경 | `Python 3.14.5` (`.venv`), `PyTorch 2.14.1+cu126`, `Torchvision 0.29.1+cu126`, `CUDA Runtime 12.6`, `cuDNN 91002` (`cuda_available = True`) |
| CV 라이브러리 및 도구 | `Ultralytics 8.4.117`, `huggingface-hub 2.6.0`, `OpenCV 5.0.0`, `NumPy 2.5.4`, `Pandas 3.1.2`, `Matplotlib 3.11.2`, `Seaborn 0.13.2`, `Pillow 13.0.0`, `psutil 7.2.2`, `nvidia-ml-py 13.615.71`, `pytest 9.2.0` |

---

## 6. 베이스라인 결과 (`E02` — 선정된 `YOLO11s`)

### 6.1 클린 Validation 베이스라인 정확도 (`1,488`장, `1,551` GT 박스, `conf = 0.25`)

| 범위 (`GT`) | TP | FP | FN | P | R | F1 | AP50 / mAP50 | AP50-95 / mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **전체 (`1,551`)** | **869** | **1,133** | **682** | **0.4341** | **0.5603** | **0.4892** | **0.4319** | **0.1965** |
| — `fire` (`642`) | 354 | 458 | 288 | 0.4360 | 0.5514 | 0.4869 | 0.4158 | 0.1751 |
| — `smoke` (`909`) | 515 | 675 | 394 | 0.4328 | 0.5666 | 0.4907 | 0.4480 | 0.2179 |

**주요 진단 소견:**
1. **로컬 CCTV 도메인과의 큰 도메인 격차(Domain Gap):** 제로샷 `E02`는 `mAP50 = 0.4319`, `mAP50-95 = 0.1965`(특히 `fire AP50-95 = 0.1751`)에 그쳐, `9,028`장 Train 세트 기반 도메인 미세조정(`E03`)의 개선 여지가 매우 큼을 보여준다.
2. **기본 임계값(`conf = 0.25`)에서 오탐과 미탐 모두 과다:** 총 `FP = 1,133` (`P = 0.4341`), `FN = 682` (`R = 0.5603`, `F1 = 0.4892`)으로, 오류 분석(7절), 도메인 미세조정 `E03`, 클래스별 임계값 최적화 `E04`(8–9절)의 직접적인 근거가 된다.

### 6.2 하드웨어 성능 벤치마크 (`E02` — `RTX 3060 12 GB` vs `i5-10400F CPU`)

> **측정 출처:** `scripts/run_benchmark.py` (`2026-12-08T14:24:06Z`, `batch=1`, `640x640`, `exclude_visualization=True`), `results/benchmark/` 저장.

#### 지연 시간 및 처리량

| 장치 | 워밍업 | 반복 x 프레임 | Model Mean (ms) | Model p50 (ms) | Model p95 (ms) | Model p99 (ms) | Model FPS | E2E Mean (ms) | E2E FPS | 이미지 디코딩 (ms) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cuda:0` (`RTX 3060`) | 50 | 3x100 | 17.33 | 16.72 | 21.23 | 24.88 | **57.70** | 25.67 | **38.95** | 7.79 |
| `cpu` (`i5-10400F`) | 10 | 3x30 | 103.58 | 103.52 | 107.84 | 109.51 | **9.65** | 118.12 | **8.47** | 9.38 |

#### 자원 사용량 및 NVML 계측

| 장치 | PyTorch Peak Alloc / Reserved (MB) | NVML VRAM Max (MB) | GPU Util Mean / Max (%) | GPU 최대 온도 (°C) | GPU 최대 전력 (W) | CPU Util Mean (%) | Process RSS Max (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cuda:0` (`RTX 3060`) | 105.09 / 130.0 | 1,492.05 | 36.68 / 40.0 | 56.0 | 59.50 | 19.41 | 1,867.36 |
| `cpu` (`i5-10400F`) | N/A | N/A | N/A | N/A | N/A | 73.60 | 1,592.91 |

**핵심 배포 시사점:**
1. **충분한 자원 여유를 갖춘 실시간 성능:** `RTX 3060`에서 `E02`는 모델 단독 **`57.70 FPS`** (`p95 = 21.23 ms`), End-to-End **`38.95 FPS`**로 CCTV 실시간 기준(25–30 FPS)을 여유 있게 상회하며, PyTorch reserved VRAM `130.0 MB`(`12 GB`의 `1.06%`), 최대 `56.0°C` / `59.50 W`만 사용한다.
2. **`5.98×` GPU 가속 및 CPU 디스패치 병목:** GPU는 CPU 대비 `5.98×` 빠르며(`57.70` vs `9.65 FPS`), CPU 단독 실행은 실시간 기준에 미달한다(`8.47 FPS` E2E). 평균 GPU 사용률이 `36.68%`(최대 `40.0%`)에 머무르는 것은 `batch = 1`이 CPU 디스패치에 부분적으로 제한됨을 의미하며, 다중 스트림 배치 추론이나 고해상도(`960px`) 확장을 위한 `~60%+` GPU 여유와 `>10.5 GB` VRAM이 남아 있다.
3. **이미지 디코딩 비중:** 1080p JPEG 읽기 및 디코딩이 `7.79 ms/프레임`(GPU E2E 지연의 **`30.3%`**)을 차지하므로, 다중 카메라 확장 시 RTSP/NVDEC 하드웨어 디코딩 적용이 권장된다.

#### 표준 목표 사양 기반 분석 추정 (`Intel Core i9 12세대 + RTX 3080 Ti`)

*(공개 하드웨어 사양과 `RTX 3060` 실측 병목 구조에 기반한 분석 추정치이며, **직접 실측값이 아님**):*
- **하드웨어 근거:** `RTX 3080 Ti`(`10,240` CUDA 코어, `34.1` TFLOPS FP32, `912 GB/s` 메모리 대역폭)는 `RTX 3060`(`3,584` 코어, `12.7` TFLOPS, `360 GB/s`) 대비 연산/대역폭이 약 **`~2.5×–2.7×`** 높으며, `i9 12세대` CPU(예: `i9-12900K`)는 `i5-10400F` 대비 싱글코어 성능이 약 **`~1.5×–1.7×`** 우수하다.
- **`YOLO11s` 예상치 (`640×640`, `batch=1`, PyTorch FP32):** `RTX 3060`의 `batch=1`이 GPU `36.68%`만 사용하는(CPU 디스패치 및 이미지 디코딩 영향) 특성상 `2.7×` 선형 증가 대신 **모델 단독 `~90–125 FPS` (`~8–11 ms/프레임`)**, **E2E `~60–75 FPS` (`~13–17 ms/프레임`, JPEG 디코딩 `~4.5–5.5 ms`로 단축)** 수준이 예상된다.
- **다중 스트림 배치 실행 (`batch >= 8`, TensorRT FP16 + NVDEC):** CPU 병목이 해소되면 `RTX 3080 Ti`는 `RTX 3060` 대비 **`~2.2×–2.6×`**에 근접하는 총 처리량 우위를 발휘해 다수의 1080p CCTV 스트림을 동시 처리할 수 있다.

- **Frozen Test (`1,463`장) 베이스라인:** *개발 단계에서 잠금 유지 후 최적화 및 Phase 09 완료 시점(9.5절)에 단 1회 평가.*

---

## 7. 베이스라인 오류 분석 (`E02` — `YOLO11s`, 클린 Val `1,488`장)

> **분석 출처:** 베이스라인 `E02`의 Validation 예측 결과(`1,488`장, `1,551` GT 박스, `conf >= 0.25`, `eval_iou = 0.50`, `results/failure_cases/E02_yolo11s_fire_smoke_val/` 저장).

총 오류 건수는 6.1절과 정확히 일치한다: **`FP = 1,133`** (`675` `smoke`, `458` `fire`), **`FN = 682`** (`394` `smoke`, `288` `fire`). 대표 FP `50`장, FN `50`장 및 종합 그리드(`fp_top_grid.png`, `fn_top_grid.png`, `failure_breakdown.png`)를 출력했다.

### 7.1 FP/FN 원인별 정량 분류 및 신뢰도 분포 (`E02`)

| False Positive 원인 (`n = 1,133`) | 건수 | 비중 | False Negative 원인 (`n = 682`) | 건수 | 비중 |
|---|---:|---:|---|---:|---:|
| `incorrect_bbox_localization` (위치 이탈) | **533** | **47.0%** | `incorrect_bbox_localization` (위치 이탈) | **323** | **47.4%** |
| `background_clutter` (복잡 배경) | 253 | 22.3% | `missed_detection_other` (기타 미탐) | 159 | 23.3% |
| `artificial_lighting` (인공 조명) | 171 | 15.1% | `below_conf_threshold_near_miss` (임계값 미달) | **120** | **17.6%** |
| `low_contrast` (저대비) | 115 | 10.2% | `small_or_distant_smoke` (소형/원거리 연기) | 37 | 5.4% |
| `small_fire_region` (소형 화염 영역) | 43 | 3.8% | `small_fire_region` (소형 화염 영역) | 18 | 2.6% |
| `incorrect_class_prediction` (클래스 오분류) | 15 | 1.3% | `low_contrast` (저대비) | 13 | 1.9% |
| `small_or_distant_smoke` (소형/원거리 연기) | 3 | 0.3% | `incorrect_class_prediction` (클래스 오분류) | 10 | 1.5% |
| — | — | — | `poor_illumination` (저조도) | 2 | 0.3% |

**`E02`의 클래스별 및 신뢰도별 오류 특성:**
- **FP 신뢰도 분포 (`n = 1,133`):** `0.25–0.40` 구간이 **`524`건(`46.2%`)**, `0.40–0.60`: `359`건(`31.7%`), `0.60–0.80`: `226`건(`19.9%`), `0.80–1.00`: `24`건(`2.1%`) → 전체 FP의 거의 절반이 기본 임계값 `0.25` 직상에 몰려 있다.
- **`fire` 특유 오류 (`458` FP / `288` FN):** 위치 이탈(`220` FP / `146` FN) 외에 조명·눈부심에 의한 **`artificial_lighting`(`171` FP — `fire` FP의 `37.3%`)**가 집중되었고, `57` FN(`19.8%`)은 `0.25` 미만 근접 미탐이었다.
- **`smoke` 특유 오류 (`675` FP / `394` FN):** 위치 이탈(`313` FP / `177` FN) 외에 **`background_clutter`(`229`)**와 **`low_contrast`(`115`)**에 FP가 집중되었고, FN은 화면 전체를 덮는 연기(`107` `missed_detection_other`), `0.25` 미만 `63`건, 그리고 `small_or_distant_smoke` `37`건(야간·암실 CCTV `OTHER` 그룹이 `27/37` 차지)에 분포했다.
- **두 클래스 간 교차 혼동**은 매우 적으며(`15` FP, `10` FN), 반대로 **박스 위치 이탈이 FP(`47.0%`)와 FN(`47.4%`) 모두의 절반 가까이**를 차지한다.

### 7.2 육안 검수를 통한 근본 원인 (`fp_top_grid.png` & `fn_top_grid.png`)

`E02`의 최고 신뢰도 Top-12 FP와 최난도 Top-12 FN을 직접 육안 확인한 결과 4가지 근본 원인이 드러났다:

1. **박스 범위/라벨링 스타일 불일치 (FP·FN 각각의 `~47%` — Top FP 12건 중 7건):** `6265_FL_GAH_00001` (`fire c=0.89`, `IoU=0.47`), `5971_SM_OLMF_00121` (`c=0.87`), `5322_SM_ENB_00121` (`c=0.86`), `4805_SM_RE_00121` (`c=0.85`), `4615_SM_RE_00241` (`c=0.85`), `3029_SM_VTSP_00121` (`c=0.84`), `0462_SM_VTSP_00121` (`c=0.83`)에서 확인됨. 제로샷 `E02`는 밀집된 화염·연기 중심부만 타이트하게 감싸는 반면 데이터셋 GT는 확산된 연기 영역이나 전체 화염 범위를 넓게 감싸(`0.10 <= IoU < 0.50`), **단일 이벤트가 1 FP와 1 FN을 동시에 유발**한다.
2. **`_FL_` 화염 클립의 동반 연기 미라벨링 (Top FP 12건 중 4건):** `4916_FL_VTSP_00241` (`smoke c=0.87`), `3096_FL_VTSP_00001` (`c=0.86`), `3961_FL_VTSP_00241` (`c=0.86`), `2690_FL_VTSP_00001` (`c=0.86`)에서 확인됨. 불타는 차량 위로 짙은 흑회색 연기 기둥이 뚜렷이 피어오르지만 `fire` 라벨만 부여되어 있어 `E02`의 정상적인 `smoke` 예측이 `background_clutter` FP로 집계된다.
3. **정적 배경 잡음 및 인공 조명:** `5393_SM_ENB_00001/00121/00241`에서 벽면에 드리운 삼각대 그림자가 지속적으로 `smoke` FP(`c = 0.81–0.85`)를 유발하며, 강한 조명/반사광(`0214_SM_ENB_00001/00121` 및 야간 장면)이 `171`건의 `fire` FP(`artificial_lighting`)를 발생시킨다.
4. **전체 화면 확산 연기 및 암실 소형 연기:** Top FN 12/12건(`0214`–`0217_SM_ENB`, `area = 99.3%–100%`)은 모두 명확한 경계 없이 카메라 시야 전체를 균일하게 덮은 안개형 연기였으며, `E02`는 어두운 실내의 소형 백색 연기 `27`건(`Inf1_smoke_white_dark_*`)도 놓쳤다.

### 7.3 `E02` 오류 분석에서 도출된 개선 우선순위

1. **우선순위 1 — 도메인 미세조정 (`E03`):** `9,028`장 Train 세트로 `YOLO11s`를 미세조정하여 1순위 병목(`~47%` 위치 이탈)을 직접 해소하고 `artificial_lighting` FP를 감축하며 실제 CCTV 도메인에 적응시킨다.
2. **우선순위 2 — Validation 전용 클래스별 신뢰도 임계값 튜닝 (`E04`):** FP의 `46.2%`가 `0.25–0.40`에 분포하고 `fire`와 `smoke`의 오류 구조가 다르므로, Validation에서 클래스별 임계값을 별도 탐색하여 Recall 저하를 최소화하면서 잔여 FP를 절감한다.
3. **우선순위 3 — 영상용 인과적 시간 평활화 (`E05`):** Phase 09에서 다중 프레임 확인(`2-of-3`, `3-of-5`, 히스테리시스, 쿨다운)을 추가해 연속 영상 스트림의 일시적 오경보 스파이크를 억제한다.

---

## 8. 개선 기법 (`E03`, `E04` & `E05` — `RTX 3060 12 GB` 실측)

Frozen Test(`1,463`장)를 건드리지 않으면서 7.3절의 근본 원인을 직접 해결하기 위해, 데이터 구축 비용이나 배포 복잡도가 높은 대안(Synthetic Data, 2단계 Cascade, Distillation 등) 대신 베이스라인 **`E02` (`YOLO11s`)** 위에 상호 보완적인 3단계 개선을 선정·구현했다:

| 개선 기법 | 자원 비용 및 지연 오버헤드 | 소요 시간 | 기대 및 실측 효과 | 선정 사유 |
|---|---|---|---|---|
| **`E03` — 도메인 미세조정** *(Domain Fine-Tuning)* | **낮음–중간:** 로컬 GPU (`4.36 GB` VRAM), 신규 라벨비 `0`, 실행 시 추가 지연 **`0 ms`** | **~75분** (RTX 3060 `30` epochs `74.69분`) | **CCTV 도메인 매우 높음 (Val `1,488`장):** `mAP50` `0.4319 -> 0.8565`, `F1` `0.4892 -> 0.8414`, FP `-78.3%` & FN `-63.9%` | 보유한 `9,028`장 Train 세트에서 경량 `YOLO11s`를 유지하며 가장 큰 성능 도약 제공 |
| **`E04` — 클래스별 임계값 튜닝** *(Per-Class Threshold Tuning)* | **매우 낮음 (~0):** 재학습 없음, 스칼라 후처리 필터(**`0 ms`** 런타임 비용) | **< 1분** (Val `289`쌍 `fire × smoke` 탐색) | **중간–우수 (Val `1,488`장):** FP 추가 `-26.8%` 절감(`246 -> 180`, `E02` 대비 총 `-84.1%`), `F1 = 0.8487`, 운영 프로필 유연 선택 | 거의 0의 비용으로 `E03`를 직접 보완 |
| **`E05` — 인과적 시간 평활화** *(Causal Temporal Smoothing)* | **매우 낮음 (~0):** CPU 슬라이딩 윈도우 카운터 + 히스테리시스 + 쿨다운(**`~0 ms`** 추론 지연, lookahead `0`) | **< 1분** (`9,239`프레임 / 실제 영상 `7`개 평가) | **영상 스트림 우수 (9.6절):** `Frame F1` `0.8173 -> 0.8323`, `Any-Hazard F1` `0.8588 -> 0.8708`, 허위 FP 구간 `-41.4% ~ -72.4%`, `phone4` 화염 FP `100%` 제거 | 가중치 변경 없이 실제 영상의 단일 프레임 노이즈와 경보 파편화 억제 |

### 8.1 기법 1 — 도메인 미세조정 (`E03`: `YOLO11s`, `640px`, `30` Epochs)

사전학습 `E02` 가중치(`firedetect-11s.pt`, `9,428,566` 파라미터, `499/499` 텐서 전체 로드)에서 초기화하여 `src/fire_smoke/train.py` 및 `scripts/run_training.py`로 전체 **`9,028`장 클린 Train 이미지(`9,349`개 박스)**에 대해 미세조정을 수행했다:

| 항목 | 설정 / 실측 결과 (`RTX 3060 12 GB`) |
|---|---|
| **학습 설정** | `imgsz=640`, `epochs=30`, `batch=16` (`0` OOM), `patience=10`, `amp=True`, `seed=42`, `workers=2` |
| **옵티마이저 및 스케줄** | `AdamW` (`lr=0.001667`, `momentum=0.9`, `weight_decay=0.0005`), cosine decay, `close_mosaic=10` (Epochs 21–30) |
| **소요 시간 및 수렴** | **`74.69분`** 만에 `30/30` epochs 완료(`~2.45분/epoch`); `val/box_loss` (`1.206 -> 1.035`), `val/cls_loss` (`1.036 -> 0.684`) 모두 과적합 없이 안정 수렴 (`training_curves.png`) |
| **GPU / RAM 자원** | PyTorch peak VRAM `3,828.5 MB` alloc / `4,360.0 MB` reserved (`12 GB`의 `35.5%`); NVML peak `5,679.2 MB`; GPU 평균 `85.3%` (`67.3°C`, `127.1 W`); CPU 평균 `36.2%`; 최대 RAM RSS `3,716.1 MB` |
| **출력 체크포인트** | `models/finetuned/E03_yolo11s_fire_smoke_finetuned_640_best.pt` (`18.27 MB`, `9,428,566` 파라미터, 클래스 `{0: 'fire', 1: 'smoke'}`, `SHA-256: 0c2c689e...aab1bf`) |

### 8.2 기법 2 — Validation 전용 클래스별 신뢰도 임계값 튜닝 (`E04`)

- **절차 (`src/fire_smoke/threshold_tuning.py`, `scripts/run_optimization.py`):** 전체 **`1,488`장 클린 Validation**(`1,551` GT 박스, `eval_iou = 0.50`)에서 `0.10`~`0.90` 범위를 `0.05` 간격으로 탐색(`17`개 전역점 및 `17 × 17 = 289`쌍 클래스별 `fire × smoke` 조합).
- **분리 실험 (`E02_thr` — Ablation):** 베이스라인 `E02`에 직접 임계값 튜닝만 적용한 경우 `F1` 상승은 **`+0.0097`**(`0.4892 -> 0.4989`, `conf = 0.30`)에 불과했다. 이는 **도메인 미세조정(`E03`)이 핵심 성능 향상 동력**이며, 임계값 튜닝(`E04`)은 `0 ms` 지연 비용으로 Precision/Recall 균형을 정밀 조정하는 역할을 함을 입증한다.
- **`E03` 기반 도출 운영 프로필 (`E04`, `results/optimized/E04_E03_yolo11s_fire_smoke_finetuned_640_val/`):**

| 운영 프로필 | 임계값 (`fire` / `smoke`) | TP | FP | FN | P | R | F1 | 적용 메모 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`E04` — 균형 (`Max F1`, 기본 고정)** | **`0.40` / `0.35`** | 1,276 | **180** | 275 | 0.8764 | 0.8227 | **0.8487** | `E03` 대비 FP 추가 `-26.8%` 절감(`246 -> 180`), 최적 전역 임계값 `0.40` (`F1 = 0.8470`) 상회 |
| *조기 경보 (`Max Recall @ P >= 0.80`)* | `0.15` / `0.20` | **1,327** | 318 | **224** | 0.8067 | **0.8556** | 0.8304 | 초기 화재·연기 미탐 최소화를 최우선 |
| *저오경보 CCTV (`Min FP @ R >= 0.80`)* | `0.40` / `0.55` | 1,242 | **145** | 309 | **0.8955** | 0.8008 | 0.8455 | `R >= 0.80`을 유지하면서 `E02` 대비 FP **`-87.2%`** 절감 |

---

## 9. 개선 전/후 비교 및 실환경 검증

> **측정 기준:** `9.1–9.4`절은 모델 선정과 임계값 고정에 사용된 **클린 Validation (`1,488`장, `1,551` GT 박스)** 결과이며, `9.5`절은 Validation에서 고정된 임계값으로 수행한 **Frozen Test (`1,463`장, `1,511` GT 박스) 단 1회 독립 검증**, `9.6`절은 **실제 영상 7개 (`Video_AI/a1_fire`) 도메인 외(OOD) 검증** 결과이다. 모두 동일 조건(`640x640`, `batch=1`, `eval_iou=0.50`, `nms_iou=0.70`, `RTX 3060 cuda:0`)에서 측정되었다.

### 9.1 베이스라인 `E02` 대비 전체 성능 추이 (`E02` -> `E03` -> `E04`)

| Exp | 기법 / 동작점 | 임계값 (`fire`/`smoke`) | TP | FP | FN | P | R | F1 | mAP50 | mAP50-95 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `E02` | `YOLO11s` 베이스라인 *(6절)* | `0.25` / `0.25` | 869 | 1,133 | 682 | 0.4341 | 0.5603 | 0.4892 | 0.4319 | 0.1965 |
| `E03` | `YOLO11s` 미세조정 (`30` ep, `640px`) | `0.25` / `0.25` | **1,305** | 246 | **246** | 0.8414 | **0.8414** | 0.8414 | **0.8565** | **0.5717** |
| `E04` *(최적)* | `E03` + 클래스별 임계값 | `0.40` / `0.35` | 1,276 | **180** | 275 | **0.8764** | 0.8227 | **0.8487** | **0.8565** | **0.5717** |

**핵심 개선 요약 (`E02` 베이스라인 -> `E03` 미세조정 -> `E04` 임계값 튜닝):**
- **탐지 및 위치 정밀도:** `mAP50` **`+0.4246`** 상승(`0.4319 -> 0.8565`, `+98.3%`, `1.98×`), `mAP50-95` **`+0.3752`** 상승(`0.1965 -> 0.5717`, **`2.91×`**)으로 박스 정밀도가 전반적으로 도약했다.
- **균형 지표 (`F1`):** 미세조정으로 **`+0.3522`** (`0.4892 -> 0.8414`), 클래스별 임계값 튜닝으로 추가 **`+0.0073`** 상승해 **`0.8487`** 달성(총 **`+0.3595`**).
- **오경보 절감 (`FP`):** `E03`에서 **`-78.3%`** (`1,133 -> 246`), `E04`에서 총 **`-84.1%`** (`1,133 -> 180`) 감축하며 Precision을 `0.4341`에서 **`0.8764`**(`+0.4423`)로 향상.
- **미탐 절감 (`FN`):** `E03`에서 **`-63.9%`** (`682 -> 246`, Recall `0.5603 -> 0.8414`), 균형점 `E04`에서 **`-59.7%`** (`682 -> 275`, Recall `0.8227`) 감축.

### 9.2 클래스별 및 객체 크기별 세부 성능 (`E02` vs `E03` vs `E04`)

| 클래스 (`GT`) | 모델 변형 (임계값) | TP | FP | FN | P | R | F1 | AP50 | AP50-95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fire` (`642`) | `E02` 베이스라인 (`0.25`) | 354 | 458 | 288 | 0.4360 | 0.5514 | 0.4869 | 0.4158 | 0.1751 |
| `fire` (`642`) | `E03` 미세조정 (`0.25`) | **510** | 116 | **132** | 0.8147 | **0.7944** | 0.8044 | **0.8225** | **0.5227** |
| `fire` (`642`) | `E04` 클래스별 (`0.40`) | 489 | **83** | 153 | **0.8549** | 0.7617 | **0.8056** | **0.8225** | **0.5227** |
| `smoke` (`909`) | `E02` 베이스라인 (`0.25`) | 515 | 675 | 394 | 0.4328 | 0.5666 | 0.4907 | 0.4480 | 0.2179 |
| `smoke` (`909`) | `E03` 미세조정 (`0.25`) | **795** | 130 | **114** | 0.8595 | **0.8746** | 0.8670 | **0.8905** | **0.6207** |
| `smoke` (`909`) | `E04` 클래스별 (`0.35`) | 787 | **97** | 122 | **0.8903** | 0.8658 | **0.8779** | **0.8905** | **0.6207** |

- **클래스 간 혼동 완전 제거:** `fire <-> smoke` 혼동 건수가 `10`건(`E02`: 화염 박스 `10`개를 연기로 오분류)에서 `E03`·`E04` 모두 **`0`건**으로 감소.
- **전 객체 크기 구간에서 고른 개선 (`E02 -> E03`, `conf = 0.25`):**

| 크기 구간 (`GT`) | `E02` mAP50 | `E03` mAP50 | Delta mAP50 | `E02` F1 | `E03` F1 |
|---|---:|---:|---:|---:|---:|
| `area_ratio.small` (`292`) | 0.2202 | **0.4979** | `+0.2777` | 0.4259 | **0.6441** |
| `area_ratio.medium` (`227`) | 0.2517 | **0.6218** | `+0.3701` | 0.3478 | **0.7305** |
| `area_ratio.large` (`1,032`) | 0.4435 | **0.8943** | `+0.4508` | 0.5074 | **0.8794** |
| `pixel_area.medium` (`97`, `32²–96² px²`) | 0.0718 | **0.3710** | `+0.2992` *(5.2×)* | 0.1801 | **0.3781** |

### 9.3 미세조정 후 원인별 오류 감소 (`E02 -> E03`, `conf = 0.25`)

7절과 동일한 오류 분석 파이프라인을 `E03`에 재실행한 결과 (`results/failure_cases/E03_yolo11s_fire_smoke_finetuned_640_val/`), `E02`의 주요 병목이 대폭 해소되었음을 확인했다:

| 오류 원인 | `E02` 베이스라인 | `E03` 미세조정 | 변화 (Delta) |
|---|---:|---:|---:|
| **전체 False Positives (`FP`)** | **1,133** | **246** | **-78.3%** |
| — `incorrect_bbox_localization` (위치 이탈) | 533 | **202** | **-62.1%** |
| — `background_clutter` (복잡 배경) | 253 | **31** | **-87.7%** |
| — `artificial_lighting` (인공 조명) | 171 | **6** | **-96.5%** |
| — `low_contrast` (저대비) | 115 | **2** | **-98.3%** |
| — `small_fire_region` (소형 화염 영역) | 43 | **3** | **-93.0%** |
| — `incorrect_class_prediction` (클래스 오분류) | 15 | **0** | **-100.0%** |
| — `small_or_distant_smoke` (소형/원거리 연기) | 3 | **2** | **-33.3%** |
| **전체 False Negatives (`FN`)** | **682** | **246** | **-63.9%** |
| — `incorrect_bbox_localization` (위치 이탈) | 323 | **103** | **-68.1%** |
| — `missed_detection_other` (기타 미탐) | 159 | **28** | **-82.4%** |
| — `below_conf_threshold_near_miss` (임계값 미달) | 120 | **44** | **-63.3%** |
| — `small_or_distant_smoke` (소형/원거리 연기) | 37 | **30** | **-18.9%** |
| — `small_fire_region` (소형 화염 영역) | 18 | 36 | `+100.0%` *(잔여 병목)* |
| — `low_contrast` (저대비) | 13 | **4** | **-69.2%** |
| — `incorrect_class_prediction` (클래스 오분류) | 10 | **0** | **-100.0%** |
| — `poor_illumination` (저조도) | 2 | **1** | **-50.0%** |

> **핵심 분석:** `E02`의 지배적 오류 원인이 대폭 줄었다: `low_contrast` FP (`-98.3%`), `artificial_lighting` FP (`-96.5%`), `background_clutter` FP (`-87.7%`), `missed_detection_other` FN (`-82.4%`), `incorrect_bbox_localization` (`-62.1%` FP / `-68.1%` FN). 미세조정 후 가장 주목할 잔여 과제는 소형 화염/연기 영역이다(모델이 작은 광점에 더 보수적으로 반응하면서 `small_fire_region` FP가 `43 -> 3`으로 준 대신 FN이 `36`건 발생, `small_or_distant_smoke` FN `30`건).

### 9.4 배포 자원 비용 보존

`E03`는 `YOLO11s` 아키텍처(`9,428,566` 파라미터, `18.27 MB`)를 그대로 유지하므로 6.2절에서 실측한 추론 속도와 자원(`RTX 3060` 기준 모델 단독 `57.70 FPS` / E2E `38.95 FPS` / PyTorch reserved VRAM `130.0 MB`)을 완벽히 보존한다. 클래스별 임계값 필터(`E04`)와 시간 평활화 필터(`E05`)는 프레임 이력에 대한 스칼라 후처리 비교만 수행하므로 추가 런타임 비용은 **`~0 ms`**이다.

### 9.5 Frozen Test 최종 1회 독립 검증 (`1,463`장, `1,511` GT 박스)

모든 가중치(`E03`)와 클래스별 임계값(`E04`: `fire=0.40, smoke=0.35`)을 Validation에서 완전히 고정한 후, **Frozen Test (`1,463`장, `782` fire / `729` smoke, `test_manifest_hash: 09ed5983...`)**를 `scripts/run_frozen_test.py --confirm-frozen-test`로 **단 1회** 잠금 해제하여 검증했다 (`results/frozen_test/`):

| Exp | 기법 / 동작점 | 임계값 (`fire`/`smoke`) | TP | FP | FN | P | R | F1 | mAP50 | mAP50-95 | `fire` F1 / AP50 | `smoke` F1 / AP50 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E02` | `YOLO11s` 베이스라인 | `0.25` / `0.25` | 773 | 1,077 | 738 | 0.4178 | 0.5116 | 0.4600 | 0.4036 | 0.1818 | `0.4844` / `0.4362` | `0.4361` / `0.3709` |
| `E03` | `YOLO11s` 미세조정 (`30` ep, `640px`) | `0.25` / `0.25` | **1,244** | 236 | **267** | 0.8405 | **0.8233** | 0.8318 | **0.8489** | **0.5871** | `0.7981` / `0.7897` | `0.8658` / `0.9081` |
| **`E04` *(최종 고정)*** | `E03` + Val 고정 임계값 *(Test 미튜닝)* | `0.40` / `0.35` | 1,218 | **165** | 293 | **0.8807** | 0.8061 | **0.8417** | **0.8489** | **0.5871** | **`0.8017`** / `0.7897` | **`0.8821`** / `0.9081` |

- **CCTV 도메인 내 뛰어난 일반화 (Val -> Frozen Test):** `E03`는 `mAP50` 차이가 단 **`-0.0076`**(`0.8565 -> 0.8489`)에 불과하고 `mAP50-95`는 오히려 **`+0.0154`**(`0.5717 -> 0.5871`) 상승하여 `E02`(`0.4036` / `0.1818`) 대비 `mAP50` **`2.10×`**, `mAP50-95` **`3.23×`**를 달성했다. Validation에서 고정한 `E04` 임계값(`0.40/0.35`)도 Test에 그대로 전이되어 `F1`을 `0.8318 -> 0.8417`(Val `0.8487` 대비 `-0.0070`)로 끌어올리고 `E03` 대비 FP를 추가로 **`-30.1%`**(`236 -> 165`, `E02` 대비 총 **`-84.7%`**) 감축했으며, `fire <-> smoke` 혼동 **`0`건**을 유지했다(`E02`는 `5`건).
- **초소형 객체 물리적 해상도 한계 실증 (`< 32² px²`, Frozen Test에만 존재하는 `51`개 박스):** `pixel_area.small`(`< 32×32 px` 박스 `51`개)에서는 `E02`, `E03`, `E04` 모두 동작 임계값 기준 **`0/51` TP**(`E03 mAP50 = 0.0362`)에 머문 반면, `pixel_area.medium`(`136`개, `32²–96² px²`)은 `mAP50`이 `0.1642 -> 0.4668`(**`2.8×`**), `F1`이 `0.1626 -> 0.5310`(**`3.3×`**)로 크게 향상되었고 `pixel_area.large`(`1,324`개)는 `mAP50 = 0.8938`(`E04 F1 = 0.8719`)에 도달했다. `1920×1080` 이미지를 `640×640`으로 축소하면 `< 32 px` 박스가 `< 10.7 px`로 압축되어 P3 특징 맵(stride 8)의 감지 한계 아래로 떨어지므로, 초소형 불꽃 탐지에는 `imgsz = 960` 또는 타일 분할 추론(`SAHI`)이 필수적임을 실험적으로 확인했다.

### 9.6 실제 영상 7개 평가, 구간 탐지 및 시간 평활화 (`E05`)

과제에서 제공한 `Video_AI/a1_fire/` 내 실제 영상 `7`개(공장 CCTV H.264 `1920×1080` @ `24 fps` 3개 및 세로 스마트폰 HEVC `1080×1920` @ `30 fps` 4개, 총 `9,239`프레임 / `314.24초`)를 `scripts/run_video_evaluation.py`로 `RTX 3060 (12 GB)`(`640×640`, `batch=1`, `nms_iou=0.70`)에서 직접 평가했다. `11`건의 화재·연기 이벤트 기준 구간(Ground Truth)은 주기적 프레임 시트(`results/video_evaluation/contact_sheets*`)로 육안 검증해 `data/ground_truth/video_events.csv`에 확정했다.

- **영상 스트림 추론 성능 실측 (`9,239`프레임, `RTX 3060 12 GB`):**
  - `E02` (`YOLO11s` 베이스라인): 모델 단독 **`59.06 FPS`** (`16.93 ms/프레임`), 디코딩+추론 E2E **`35.03 FPS`** (`28.55 ms/프레임`), PyTorch Peak VRAM `106.87 / 162.0 MB`, NVML Max `1,194.97 MB`, GPU 평균 사용률 `37.2%`(최대 `46.0%`), `57.0°C`, `52.31 W`, CPU `21.22%`, RAM `1,604.51 MB`.
  - `E03` (`YOLO11s` 미세조정): 모델 단독 **`60.79 FPS`** (`16.45 ms/프레임`), E2E **`36.39 FPS`** (`27.48 ms/프레임`), PyTorch Peak VRAM `129.94 / 182.0 MB`, NVML Max `1,482.54 MB`, GPU 평균 사용률 `37.22%`(최대 `49.0%`), `60.0°C`, `35.44 W`, CPU `20.97%`, RAM `1,643.23 MB`.
  - 두 모델 모두 CPU 디코딩 기반 `1080×1920` HEVC 스트림에서도 실시간 `24–30 FPS` 기준을 초과 달성했다.

- **인과적 시간 평활화 구성 비교 (`E05`, lookahead `0`, 하한 히스테리시스 `0.20`, 쿨다운 `5.0s`):**

| 구성 (`fire / smoke` 임계값) | Frame P | Frame R | Frame F1 | Neg FP Frames (`FPR`) | 허위 FP 구간 | 총 구간 수 | 탐지 지연 | Any-Hazard F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `E02_baseline_single_frame` (`0.25/0.25`) | 0.8844 | 0.7596 | 0.8173 | 875 (`9.06%`) | 145 | 676 | 4.67s | 0.8588 |
| `E05_E02_consecutive_3` | **0.8984** | 0.6982 | 0.7857 | **696 (`7.20%`)** | **40 (`-72.4%`)** | **264 (`-60.9%`)** | 5.43s | 0.8228 |
| `E05_E02_k_of_n_2_of_3` | 0.8908 | 0.7603 | 0.8204 | 822 (`8.51%`) | 71 | 388 | 5.36s | 0.8604 |
| `E05_E02_k_of_n_3_of_5` | 0.8928 | 0.7630 | 0.8228 | 808 (`8.36%`) | 77 | 407 | 5.36s | 0.8617 |
| **`E05_E02_k_of_n_5_of_10` *(선정)*** | 0.8976 | **0.7759** | **0.8323** | 780 (`8.07%`) | 85 (`-41.4%`) | 466 | 5.43s | **0.8708** |
| `E04_finetuned_single_frame` (`0.40/0.35`) | 0.7166 | 0.0510 | 0.0953 | 178 (`1.84%`) | 7 | 105 | 1.08s | 0.1054 |

- **영상별 화재·연기 구간 탐지 결과 (`GT` vs `E05_E02_k_of_n_5_of_10` 및 `E04` 대조):**

| 영상 (사양) | GT 구간 (`video_events.csv`) | `E05` 탐지 구간 *(총 활성 시간)* | `E04` 대조 및 실측 오류 기록 |
|---|---|---|---|
| `factory1.mp4` (`1080p, 24fps, 8.04s`) | `smoke 2.25–8.04s`, `fire 2.75–8.04s` | `fire 4.29–8.04s` (`3.75s`), `smoke 5.50–8.04s` (`2.54s`) | 정상 구간 `0–2.25s` FP `0`; `E04`는 `fire 4.25–8.04s` 탐지, 흑연기 미탐(`0s`). |
| `factory2.mp4` (`1080p, 24fps, 8.04s`) | `smoke 2.25–8.04s`, `fire 4.25–8.04s` | `smoke 2.96–8.04s` (`5.08s`), `fire 4.42–8.04s` (`3.62s`) | 정상 구간 `0–2.25s` FP `0`; `E04`는 `fire 4.33–8.04s`, `smoke 3.25–4.46s` (`0.83s`) 탐지. |
| `factory3.mp4` (`1080p, 24fps, 15.04s`) | `smoke 11.00–15.04s`, `fire 11.25–15.04s` | `fire 4.54–15.04s` (`10.50s`), `smoke 11.96–15.04s` (`3.08s`) | **`E05`가 `E02`의 초반(`0–1.2s`) 연기 FP 완전 제거**; `E02`·`E04` 모두 주황 반사 안전조끼(`4.38–11.25s`)를 `fire`로 오탐. |
| `phone1.mp4` (`1080×1920, 30fps, 52.28s`) | `fire 0.00–52.27s` | `fire 0.13–52.27s` (`50.97s` = `97.5%`), `smoke 0.13–3.43s` (`3.20s`) | `E05`는 이벤트 전 구간을 안정 추적; `E04`는 세로/야외 도메인 이동으로 `1.23s`만 활성. |
| `phone2.mp4` (`1080×1920, 30fps, 92.65s`) | `fire 0.00–92.65s`, `smoke 0.00–16.00s` | `fire 0.20–91.98s` (`82.93s`), `smoke 3.17–92.25s` (`2.63s`) | `E05`는 강한 화염에서 안정적; `E04`는 화염 `0.43s`만 활성. |
| `phone3.mp4` (`1080×1920, 30fps, 109.59s`) | `fire 28.00–109.58s` | `fire 0.97–109.58s` (`83.89s`), `smoke 30.91–85.08s` (`1.40s`) | `E02/E05`의 `0–28s` FP는 콘크리트 바닥 노란 페인트 표시에서 기인; `E04`는 화염 `0.76s`만 활성. |
| `phone4.mp4` (`1080×1920, 30fps, 28.61s`) | `smoke 0.00–28.61s` (**화염 없음**) | **`fire None`**, `smoke 0.17–26.60s` (`6.10s`) | **`E05`가 `E02`의 화염 FP `8`개 구간(`9.34–13.54s`) 100% 제거**; `E04`는 화염 FP `0`건, 백색 연기 `3.06s` 탐지. |

- **실제 영상 평가에서 확인된 3가지 핵심 기술 발견:**
  1. **인과적 시간 평활화 `E05`는 `0 ms` 비용으로 안정성을 뚜렷이 개선:** `E05_E02_k_of_n_5_of_10`은 `Frame P` (`0.8844 -> 0.8976`), `Frame R` (`0.7596 -> 0.7759`), `Frame F1` (`0.8173 -> 0.8323`), `Any-Hazard F1` (`0.8588 -> 0.8708`)을 동시에 끌어올리고, 허위 FP 구간을 **`-41.4%`** (`145 -> 85`) 줄였으며, `phone4.mp4`의 화염 오탐과 `factory3.mp4` 초반 연기 오탐을 **100%** 제거했다. 초강력 노이즈 억제가 필요한 시나리오에서는 `E05_E02_consecutive_3`가 허위 FP 구간 **`-72.4%`** (`145 -> 40`) 및 경보 파편화 **`-60.9%`** (`676 -> 264`) 감소를 달성한다.
  2. **세로 스마트폰 영상(`phone1–3`)에서의 `E03/E04` 도메인 이동 및 치명적 망각(OOD Domain Shift / Catastrophic Forgetting):** `E03/E04`는 CCTV 도메인 내에서는 탁월한 일반화(9.5절: `Frozen Test mAP50 = 0.8489`, `F1 = 0.8417`)와 공장 화염 탐지(`factory1–2`, `factory1–2, phone4` 화염 FP `0`)를 보였으나, 고정 가로 CCTV 이미지에만 30 epoch 전체 네트워크 미세조정을 수행한 결과 주간 야외 근접 세로 스마트폰 영상(`phone1–3`)에서 재현율이 급락했다(전체 7개 영상 `Frame R = 5.10%`). 또한 학습 데이터 `_FL_` 클립의 흑연기 라벨 누락(7.2절 발견)이 `E03/E04`가 화염 동반 시 흑연기를 억제하도록 직접 작용했다(`factory1, factory3`; 반면 단독 백색 연기 `phone4`는 탐지).
  3. **산업 현장 하드 부정 함정(Hard-Negative Traps):** `E02` (`conf ~ 0.56`)와 `E03/E04` (`conf ~ 0.80`) 모두 `factory3.mp4` (`4.38–11.25s`)의 주황 반사 안전조끼를 `fire`로 오탐했고, `E02`는 `phone3.mp4` (`0–28s`)의 콘크리트 바닥 노란 페인트를 `fire`로 오탐했다 — 다음 학습 주기에서 PPE/산업 배경 하드 부정 샘플 보강이 필수임을 직접 입증한다.
- **시각화 및 데모 산출물:** 영상 7개 타임라인 차트(`results/video_evaluation/video_timeline_comparison.png`), 전체 탐지 구간표(`results/video_evaluation/detected_segments.csv`), `E02` vs `E05` 직접 비교 데모 영상 4개(`results/demo_videos/{factory1,factory2,factory3,phone4}_compare_E02_vs_E05.mp4`).

---

## 10. 한계점 및 향후 발전 방향

전체 실험(Validation, Frozen Test, 실제 영상 7개 — `RTX 3060 12 GB`) 결과 종합:
1. **단일 도메인 미세조정 시 도메인 이동(OOD Domain Shift) 위험:** 9.5절과 9.6절을 대조하면 `E03/E04`는 동일 CCTV 도메인 Frozen Test에서 `mAP50 = 0.8489`를 달성했지만 야외 근접 세로 스마트폰 영상(`phone1–3`)에서 재현율이 급락했다. 최우선 해결책: 다중 도메인 혼합 미세조정(D-Fire/야외 근접 샘플 `30%` + CCTV 데이터 `70%`), 백본 일부 동결, 또는 학습률 하향(`lr0 <= 0.001`)으로 치명적 망각 방지.
2. **산업용 하드 부정 샘플 부재 (학습 데이터 부정 샘플 `0%`):** 정상 배경 프레임 부재로 `E02`와 `E03/E04` 모두 주황 반사 안전조끼(`factory3.mp4`)와 노란 페인트(`phone3.mp4`)에서 오탐에 취약하다. 24/7 상용 배포 전 `10–20%`의 하드 부정 배경 프레임(주황/노랑 PPE, 공장 조명, 용접 불꽃, 바닥 반사광) 보강이 필요하다.
3. **초소형 화염(`< 32² px²`)에 대한 `640×640` 입력 해상도 한계:** Frozen Test(9.5절)에서 중형 박스(`32²–96² px²`)가 `mAP50 2.8×` 향상된 반면 `< 32×32 px` 초소형 박스는 `E02`, `E03`, `E04` 모두 `0/51` TP에 그쳤다(`640px` 입력에서 `< 10.7 px`로 축소). 고해상도 미세조정(`imgsz = 960`) 또는 타일 분할 추론(`SAHI`)이 초기 미세 불꽃 탐지의 가장 직접적인 해법이다.
4. **화염 클립 동반 연기 라벨 일관성 부족:** `_FL_` 학습 클립의 흑연기 미라벨링(7.2절)이 `factory1`, `factory3`에서 `E03/E04`의 흑연기 억제를 직접 유발했다. 화염과 연기가 공존하는 프레임에 `smoke` 라벨을 일관되게 보완해야 한다.
5. **기반 가중치 라이선스 및 다중 스트림 상용 최적화:** 베이스 가중치 `leeyunjai/yolo11-firedetect`는 라이선스가 불명확하고 Ultralytics AGPL-3.0을 계승하므로 상용 배포 시 상업적 허용 아키텍처/가중치로 재학습해야 하며, Full HD/HEVC 영상에서 CPU 디코딩이 E2E 지연의 `~30–40%`를 차지하므로 **TensorRT FP16 + NVDEC 하드웨어 디코딩** 결합 배포가 필요하다.

---

## 부록 A — 재현 명령어, 산출물 및 검증 내역

- **실험적 dHash 임계값 보정 (`results/dataset_analysis/duplicate_images.csv`):** 원본 Train/Val 교차 쌍의 동일 카메라 일치 정밀도: `Hamming=0`: `607/609 (99.7%)`, `1`: `1,294/1,303 (99.3%)`, `2`: `1,619/1,632 (99.2%)`, `3`: `1,822/1,846 (98.7%)`, `4`: `1,783/1,838 (97.0%)`, `5`: `1,743/1,824 (95.6%)`, `6`: `1,666/1,792 (93.0%)`. `configs/data.yaml`에 `<= 3`으로 고정.
- **Phase 02–03 산출물:** `results/dataset_analysis/*`(보고서 8종 + PNG 차트 7종), `data/manifests/*`(`manifest_hash: ca08a9ee...`, `test_manifest_hash: 09ed5983...`; `train`/`val`/`test` 파일 목록 100% bit-for-bit 일치), `data/processed/fire_smoke/data.yaml`.
- **Phase 04–05 산출물 (`results/baseline/` — `1,488`장 Val 기준 동기화):** `model_metadata.json`, `model_comparison.csv`, `model_selection.md`, `baseline_summary.json`, 및 `E01_yolov8n_fire_smoke_val/`, `E02_yolo11s_fire_smoke_val/`.
- **Phase 06 산출물 (`results/benchmark/` — `RTX 3060 12 GB` 검증):** `benchmark_results.json`, `benchmark_summary.csv`, `benchmark_report.md`, `latency_comparison.png`.
- **Phase 07 산출물 (`results/failure_cases/E02_yolo11s_fire_smoke_val/` — `1,488`장 Val 기준 동기화):** `fp_cases.csv`(`1,133`행), `fn_cases.csv`(`682`행), `failure_summary.json`, `failure_analysis.md`, `fp_images/`(`50`장), `fn_images/`(`50`장), `fp_top_grid.png`, `fn_top_grid.png`, `failure_breakdown.png`.
- **Phase 08 산출물 (`1,488`장 Val 기준 동기화, `RTX 3060 12 GB`):**
  - 미세조정 체크포인트: `models/finetuned/E03_yolo11s_fire_smoke_finetuned_640_best.pt` (`SHA-256: 0c2c689ecce34f4c9baf5a3c5561523f882e47e71f76d6fc1acdca0de0aab1bf`).
  - 학습 및 Val 평가 (`results/training/E03_yolo11s_fire_smoke_640/`): `training_summary.json`, `training_report.md`, `training_curves.png`, `dataset_resolved.yaml`, `config_snapshot.json`, `ultralytics_run/results.csv`, `eval_val/{metrics.json,raw_predictions.csv,raw_predictions.json}`, `results/training/latest_training_summary.json`.
  - 임계값 튜닝 (`results/optimized/E04_E03_yolo11s_fire_smoke_finetuned_640_val/` 및 분리 실험 `E02_thr_E02_yolo11s_fire_smoke_val/`): `threshold_tuning_summary.json`, `threshold_tuning_report.md`, `global_sweep.csv`, `per_class_sweep.csv`, `threshold_curves.png`, `results/optimized/latest_threshold_tuning.json`.
  - 미세조정 후 오류 분석 (`results/failure_cases/E03_yolo11s_fire_smoke_finetuned_640_val/`): `fp_cases.csv`(`246`행), `fn_cases.csv`(`246`행), `failure_summary.json`, `failure_analysis.md`, `fp_images/`(`50`장), `fn_images/`(`50`장), `fp_top_grid.png`, `fn_top_grid.png`, `failure_breakdown.png`.
- **Frozen Test 검증 산출물 (`results/frozen_test/` — `1,463`장 Test 단 1회 해제, `RTX 3060 12 GB`):** `frozen_test_comparison.csv`, `frozen_test_summary.json`, `frozen_test_report.md`, 및 `E02_yolo11s_fire_smoke_test/`, `E03_yolo11s_fire_smoke_finetuned_640_test/`, `E04_per_class_threshold_test/`.
- **Phase 09 산출물 (`Video_AI/a1_fire` 7개 영상 평가 및 시간 평활화 `E05`, `RTX 3060 12 GB`):**
  - 시각 검증 이벤트 GT: `data/ground_truth/video_events.csv` (영상 `7`개, 이벤트 `11`건).
  - 평가 출력 (`results/video_evaluation/`): `video_metadata.csv`, `video_hardware_benchmark.csv`, `temporal_comparison.csv`, `detected_segments.csv`, `video_evaluation_summary.json`, `video_evaluation_report.md`, `video_timeline_comparison.png`, `frame_predictions/{E02,E03}_frame_predictions.json`, `video_failure_samples/`.
  - 비교 데모 영상 (`results/demo_videos/`): `factory1_compare_E02_vs_E05.mp4`, `factory2_compare_E02_vs_E05.mp4`, `factory3_compare_E02_vs_E05.mp4`, `phone4_compare_E02_vs_E05.mp4`.
- **`RTX 3060 (12 GB)`에서 실행한 정확한 재현 명령어 (`.venv`, Python `3.14.5`):**
  ```powershell
  # Phase 01 — 환경 점검 (RTX 3060 12 GB + CUDA 12.6)
  .\.venv\Scripts\python.exe scripts/check_environment.py

  # Phase 03 — 누수 없는 균형 분할 (Option A + --balance-val-test: 9,028 Train / 1,488 Val / 1,463 Test)
  .\.venv\Scripts\python.exe scripts/prepare_dataset.py --apply-split --dataset-root "C:\project\orbro_techassign\data\raw\fire&smoke" --copy-mode hardlink --group-overrides data/manifests/manual_group_overrides.csv --resolve-val-leakage reallocate_to_train --exclude-missing-labels --balance-val-test --skip-plots

  # Phase 04 — 2클래스 사전학습 모델 검증 및 다운로드
  .\.venv\Scripts\python.exe scripts/download_models.py

  # Phase 05 — Validation 베이스라인 평가 및 모델 선정 (1,488장 Val)
  .\.venv\Scripts\python.exe scripts/run_baseline.py --split val

  # Phase 06 — 하드웨어 벤치마크 (RTX 3060 GPU vs i5-10400F CPU + NVML + psutil)
  .\.venv\Scripts\python.exe scripts/run_benchmark.py

  # Phase 07 — Validation 베이스라인 오류 분석 (E02 YOLO11s, 1,488장 Val)
  .\.venv\Scripts\python.exe scripts/run_failure_analysis.py --split val

  # Phase 08 (기법 1) — E03 미세조정 (YOLO11s, imgsz=640, epochs=30, batch=16) 및 Val 동기화 (--eval-only)
  .\.venv\Scripts\python.exe scripts/run_training.py --confirm-training --imgsz 640 --epochs 30 --batch 16
  .\.venv\Scripts\python.exe scripts/run_training.py --eval-only

  # Phase 08 (기법 2) — E04 클래스별 임계값 튜닝 (및 E02_thr 분리 실험, 1,488장 Val)
  .\.venv\Scripts\python.exe scripts/run_optimization.py
  .\.venv\Scripts\python.exe scripts/run_optimization.py --experiment-dir results/baseline/E02_yolo11s_fire_smoke_val --experiment-id E02_thr

  # Phase 08 (진단) — 미세조정 후 오류 분석 (E03, 1,488장 Val)
  .\.venv\Scripts\python.exe scripts/run_failure_analysis.py --experiment-dir results/training/E03_yolo11s_fire_smoke_640/eval_val --split val

  # Frozen Test 최종 1회 독립 검증 (1,463장 Test — E02, E03, Val 고정 E04)
  .\.venv\Scripts\python.exe scripts/run_frozen_test.py --confirm-frozen-test

  # Phase 09 — 실제 영상 7개 평가, 구간 탐지, 시간 평활화 E05 및 데모 영상 출력
  .\.venv\Scripts\python.exe scripts/run_video_evaluation.py --videos-dir Video_AI/a1_fire --ground-truth data/ground_truth/video_events.csv
  ```
- **자동 테스트 검증:** `.\.venv\Scripts\python.exe -m pytest -v` — 11개 테스트 파일(`tests/test_benchmark_and_failure.py`, `tests/test_config.py`, `tests/test_dataset_audit.py`, `tests/test_dataset_split.py`, `tests/test_environment.py`, `tests/test_inference_integration.py`, `tests/test_metrics.py`, `tests/test_model_registry.py`, `tests/test_training_and_tuning.py`, `tests/test_video_and_temporal.py`, `tests/test_yolo_utils.py`)에서 **`37 passed in 53.09s`**.
