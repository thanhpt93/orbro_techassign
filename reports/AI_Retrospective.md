# Đánh Giá Quá Trình Sử Dụng AI (AI Retrospective)

Trong bài tập **Task A1 (Phát hiện lửa và khói trong video)**, tôi sử dụng công cụ AI **Antigravity Agent** (JetBrains IDE) xuyên suốt từ kiểm toán dữ liệu đến đánh giá video thực tế. Kinh nghiệm triển khai cho thấy AI chỉ thực sự hiệu quả khi kết hợp với kiểm chứng thủ công và tư duy phản biện kỹ thuật.

## 1. Những khâu AI hỗ trợ hiệu quả

AI giúp tăng tốc mạnh ở các tác vụ có cấu trúc rõ ràng: thiết kế mã nguồn dạng module (`src/fire_smoke/`), cấu hình YAML, kiểm toán rò rỉ dữ liệu (`SHA-256` + `dHash`), tính `mAP50`/`mAP50-95` chuẩn COCO 101 điểm, đo chuẩn GPU/CPU qua `pynvml`/`psutil`, cài đặt bộ lọc làm mượt nhân quả (`CausalTemporalSmoother`) kèm `37` unit tests tự động, và xuất biểu đồ/video demo đối chiếu.

## 2. Nội dung bắt buộc phải tự kiểm chứng thủ công

Mọi kết luận về dữ liệu thật và hành vi mô hình đều được đối chiếu trực tiếp bằng mắt và từ tệp đo gốc. Tôi tự xác minh phần cứng thực tế (`RTX 3060 12 GB`, `i5-10400F`, `Python 3.14.5`), rà soát lưới lỗi `fp_top_grid.png`/`fn_top_grid.png`, kiểm tra trực quan khung hình của `7` video trong `Video_AI/a1_fire/` để tự lập mốc GT `video_events.csv`, và xác thực `0` rò rỉ giữa `train`/`val`/`test`. Bước xem ảnh trực tiếp giúp phát hiện nhãn khói bị bỏ trống trên clip lửa `_FL_`, lỗi nhận nhầm áo phản quang cam (`factory3.mp4`) và vệt sơn vàng (`phone3.mp4`).

## 3. Các trường hợp AI xử lý thiếu sót hoặc sai lệch

- **Lệch tỷ lệ chia tập & ngưỡng trùng lặp quá rộng:** Thuật toán chia tập ban đầu có lỗi phạt bất đối xứng làm lệch tỷ lệ sang `87.1%/12.9%`, còn `dHash <= 6` gộp nhầm ảnh khác bối cảnh; cần hiệu chuẩn thực nghiệm về `dHash <= 3` và sửa thuật toán cân bằng.
- **Sai khóa JSON khi chạy Frozen Test (`E04`):** Script ban đầu đọc khóa `detections` thay vì `predictions` trong `raw_predictions.json` khiến lần chạy đầu `E04` trả về `0` TP; lỗi được phát hiện ngay qua log và sửa kịp thời.
- **Đánh giá lạc quan trước khi kiểm thử ngoại miền:** `E03/E04` tăng mạnh trên tập CCTV (`mAP50 = 0.8565`), nhưng chạy trên `7` video thật mới bộc lộ suy giảm Recall nặng trên video điện thoại dọc ngoài trời (`phone1–3`), từ đó xác định hướng khắc phục thực tế (tinh chỉnh đa miền + mẫu âm PPE).

**Kết luận:** AI rất mạnh về tốc độ hiện thực hóa, nhưng kỹ sư phải trực tiếp kiểm chứng dữ liệu, số liệu thực thi và hành vi ngoại miền.
