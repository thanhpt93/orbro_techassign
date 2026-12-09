# One-Time Frozen Test Evaluation Report (E02 vs E03 vs E04)

- **Split:** `test` (`1463` images, `1511` GT boxes)
- **Test Manifest Hash:** `09ed598330fb31d0c1e5c84bac13ed99c2ebc2e05d15c657d54fd4fe275fa53c`
- **E04 Thresholds (Val-locked, zero tuning on Test):** `fire=0.40`, `smoke=0.35`

| Exp | Model / Operating Point | Thresholds | TP | FP | FN | P | R | F1 | mAP50 | mAP50-95 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `E02` | YOLO11s Baseline | `0.25 / 0.25` | 773 | 1077 | 738 | 0.4178 | 0.5116 | 0.4600 | 0.4036 | 0.1818 |
| `E03` | YOLO11s Fine-Tuned (30ep, 640px) | `0.25 / 0.25` | 1244 | 236 | 267 | 0.8405 | 0.8233 | 0.8318 | 0.8489 | 0.5871 |
| `E04` | E03 + Val-Locked Per-Class Thresholds | `0.40 / 0.35` | 1218 | 165 | 293 | 0.8807 | 0.8061 | 0.8417 | 0.8489 | 0.5871 |
