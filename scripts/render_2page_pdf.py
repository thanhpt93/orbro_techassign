"""Render the publication-grade visual 2-page A4 PDF report via headless Chrome.

Supports `--lang vi` (outputs `reports/A1_Report_2Page_VI.pdf` from `reports/figures_2page/`)
and `--lang en` (outputs `reports/A1_Report_2Page_EN.pdf` from `reports/figures_2page_en/`).
"""

from __future__ import annotations

import argparse
import base64
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHROME_EXE = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")

SHARED_CSS = """
  @page {
    size: A4 portrait;
    margin: 7.5mm 8.5mm;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: "Segoe UI", "Roboto", Arial, sans-serif;
    font-size: 7.55pt;
    line-height: 1.32;
    color: #1e293b;
    background: #ffffff;
  }
  code {
    font-family: Consolas, "Cascadia Code", monospace;
    font-size: 7.0pt;
    background: #f1f5f9;
    color: #0f172a;
    padding: 0.5px 2.5px;
    border-radius: 2px;
  }
  strong { color: #0f172a; }

  .banner {
    background: linear-gradient(135deg, #162e4d 0%, #244b7a 100%);
    color: #ffffff;
    padding: 7px 11px;
    border-radius: 5px;
    margin-bottom: 6px;
  }
  .banner h1 {
    font-size: 12.2pt;
    font-weight: 700;
    letter-spacing: 0.1px;
    margin-bottom: 2.5px;
  }
  .banner .meta {
    font-size: 6.95pt;
    color: #dbeafe;
    line-height: 1.32;
  }
  .banner strong { color: #ffffff; }
  .banner .meta code {
    background: rgba(255,255,255,0.16);
    color: #ffffff;
    font-size: 6.7pt;
    padding: 0.5px 3px;
  }

  .kpi-row {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 6px;
    margin-bottom: 6px;
  }
  .kpi {
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-top: 2.6px solid #1b8a5a;
    border-radius: 4px;
    padding: 4.5px 6.5px;
  }
  .kpi.blue { border-top-color: #2b6cb0; }
  .kpi.navy { border-top-color: #1b365d; }
  .kpi.amber { border-top-color: #d97706; }
  .kpi .val {
    font-size: 10.6pt;
    font-weight: 800;
    color: #0f172a;
    line-height: 1.1;
  }
  .kpi .val span {
    font-size: 7.1pt;
    font-weight: 700;
    color: #1b8a5a;
  }
  .kpi.blue .val span { color: #2b6cb0; }
  .kpi.amber .val span { color: #b45309; }
  .kpi .lbl {
    font-size: 6.65pt;
    color: #475569;
    margin-top: 1.5px;
    line-height: 1.22;
  }

  h2 {
    font-size: 8.6pt;
    font-weight: 700;
    color: #1b365d;
    border-bottom: 1.2px solid #cbd5e1;
    padding-bottom: 1.5px;
    margin: 5.5px 0 3.5px 0;
    display: flex;
    align-items: center;
    gap: 5px;
  }
  .sec-num {
    background: #1b365d;
    color: #ffffff;
    font-size: 6.8pt;
    font-weight: 700;
    padding: 0.5px 4.5px;
    border-radius: 2.5px;
  }

  .two-col {
    display: grid;
    grid-template-columns: 1.03fr 0.97fr;
    gap: 9px;
    margin-bottom: 4px;
  }
  .two-col h2 { margin-top: 2px; }

  ul {
    padding-left: 11px;
    margin: 2px 0 3px 0;
  }
  li {
    margin-bottom: 2px;
    text-align: justify;
  }

  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 6.85pt;
    margin: 3px 0 4px 0;
  }
  th {
    background: #eef3f8;
    color: #1b365d;
    font-weight: 700;
    border: 0.6px solid #cbd5e1;
    padding: 2.2px 3.5px;
    text-align: left;
  }
  td {
    border: 0.6px solid #cbd5e1;
    padding: 2.1px 3.5px;
    vertical-align: middle;
  }
  tr:nth-child(even) td { background: #fafbfd; }
  tr.hl td { background: #edf7f2 !important; font-weight: 600; }
  .num { text-align: right; font-variant-numeric: tabular-nums; }

  .fig-box {
    border: 0.7px solid #dbe2ea;
    border-radius: 4px;
    padding: 3.5px 4px 2.5px 4px;
    background: #ffffff;
    margin: 3.5px 0 4px 0;
    text-align: center;
  }
  .fig-box img {
    width: 100%;
    height: auto;
    display: block;
    margin: 0 auto;
  }
  .fig-cap {
    font-size: 6.65pt;
    color: #475569;
    text-align: left;
    margin-top: 2.5px;
    padding-top: 2px;
    border-top: 0.5px dashed #e2e8f0;
    line-height: 1.25;
  }

  .page-break {
    page-break-before: always;
    break-before: page;
  }

  .p2-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 6.8pt;
    color: #64748b;
    border-bottom: 0.8px solid #cbd5e1;
    padding-bottom: 2.5px;
    margin-bottom: 4px;
  }
  .p2-header strong { color: #1b365d; }

  .lim-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 5.5px;
    margin: 3.5px 0 4.5px 0;
  }
  .lim-card {
    background: #f8fafc;
    border: 0.7px solid #cbd5e1;
    border-left: 2.8px solid #d9483b;
    border-radius: 3.5px;
    padding: 4px 6px;
    font-size: 7.0pt;
    line-height: 1.28;
  }
  .lim-card.amber { border-left-color: #d97706; }
  .lim-card.blue { border-left-color: #2b6cb0; }
  .lim-card.teal { border-left-color: #1b8a5a; }
  .lim-card .lt {
    font-weight: 700;
    color: #0f172a;
    margin-bottom: 1.5px;
  }

  .footer-box {
    background: #f1f5f9;
    border: 0.7px solid #cbd5e1;
    border-radius: 4px;
    padding: 4px 7px;
    font-size: 6.75pt;
    color: #334155;
    line-height: 1.3;
  }
"""


def _b64_img(fig_dir: Path, name: str) -> str:
    path = fig_dir / name
    if not path.exists():
        raise FileNotFoundError(f"Missing figure {path}. Run scripts/build_2page_report_assets.py first.")
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def build_body_vi(fig1: str, fig2: str, fig3: str, fig4: str) -> str:
    return f"""
<!-- ==================== PAGE 1 ==================== -->
<div class="banner">
  <h1>Báo Cáo Kỹ Thuật Task A1 — Cải Thiện Phát Hiện Lửa &amp; Khói Trong Video</h1>
  <div class="meta">
    <strong>Dự án:</strong> <code>ORBRO-Fire-Smoke-Detection-A1</code> &nbsp;|&nbsp; <strong>Bài tập:</strong> A1 (ORBRO Vina AI Engineer Assessment) &nbsp;|&nbsp; <strong>Ngày:</strong> <code>2026-12-09</code><br/>
    <strong>Thiết bị đo thực tế:</strong> Windows 11 · <code>Intel Core i5-10400F</code> (6C/12T) · <code>15.93 GB</code> RAM · <code>NVIDIA GeForce RTX 3060 (12 GB)</code> · Driver <code>610.88</code> · CUDA <code>12.6</code> · PyTorch <code>2.14.1+cu126</code> · Ultralytics <code>8.4.117</code> (<code>Python 3.14.5</code>)
  </div>
</div>

<div class="kpi-row">
  <div class="kpi">
    <div class="val">0.8489 <span>(2.10×)</span></div>
    <div class="lbl"><strong>mAP50 Frozen Test</strong> (<code>1,463</code> ảnh)<br/>mAP50-95: <code>0.5871</code> (<code>3.23× E02</code>)</div>
  </div>
  <div class="kpi blue">
    <div class="val">-84.7% <span>FP</span></div>
    <div class="lbl"><strong>Cắt báo động giả</strong> (<code>1,077→165</code>)<br/><code>E04</code> Val-Locked · <code>0</code> nhầm lớp</div>
  </div>
  <div class="kpi navy">
    <div class="val">38.9 / 35.0 <span>FPS</span></div>
    <div class="lbl"><strong>E2E RTX 3060</strong> (Ảnh / 7 Video)<br/><code>130 MB</code> VRAM · <code>~75–95 FPS</code> 3080 Ti</div>
  </div>
  <div class="kpi amber">
    <div class="val">-41.4% <span>~ -72.4%</span></div>
    <div class="lbl"><strong>Cụm FP giả Video</strong> (<code>E05</code>)<br/>Frame F1 <code>0.8323</code> · Xóa 100% FP <code>phone4</code></div>
  </div>
</div>

<div class="two-col">
  <div>
    <h2><span class="sec-num">1</span> Phân Tích Dữ Liệu &amp; Chống Rò Rỉ</h2>
    <ul>
      <li><strong>Tập ảnh CCTV 2 lớp (<code>0: fire</code>, <code>1: smoke</code>):</strong> <strong><code>11,979</code></strong> ảnh–nhãn hợp lệ (<code>12,411</code> boxes: <code>50.5%</code> fire / <code>49.5%</code> smoke; loại <code>28</code> ảnh thiếu nhãn; <strong><code>0%</code> mẫu âm</strong>). <code>87.1%</code> Full HD <code>1920×1080</code>. Kích thước lệch mạnh: <code>fire</code> nhỏ (trung vị <code>1.32%</code> ảnh; <code>281</code> box <code>&lt; 32² px²</code>), <code>smoke</code> rộng (trung vị <code>40.0%</code>, <code>p95 = 92.7%</code>).</li>
      <li><strong>Chống rò rỉ chuỗi khung hình:</strong> Phát hiện <code>5,390</code> cặp gần trùng (<code>dHash &lt;= 3</code>, <code>98.7–99.7%</code> cùng camera) chéo Train/Val gốc. Gom nguyên tử theo video + <code>SHA-256</code> + <code>dHash &lt;= 3</code> thành <code>3,735</code> nhóm độc lập, chia sạch <strong><code>9,028</code> Train / <code>1,488</code> Val / <code>1,463</code> Frozen Test</strong> — <strong><code>0</code> rò rỉ</strong>.</li>
      <li><strong>Bộ 7 video thực tế (<code>Video_AI/a1_fire</code>):</strong> <code>3</code> clip CCTV xưởng H.264 <code>1080p@24fps</code> (<code>factory1–3</code>, <code>31.1s</code>) + <code>4</code> clip điện thoại HEVC dọc <code>1080×1920@30fps</code> (<code>phone1–4</code>, <code>283.1s</code>); tổng <strong><code>9,239</code> khung (<code>314.24s</code>)</strong>, <code>11</code> sự kiện GT xác minh trực quan.</li>
    </ul>
  </div>

  <div>
    <h2><span class="sec-num">2</span> Phương Pháp Đo &amp; Lựa Chọn Mô Hình</h2>
    <ul>
      <li><strong>Chuẩn đo thống nhất:</strong> <code>640×640</code>, <code>batch=1</code>, <code>conf=0.25</code>, <code>eval_iou=0.50</code>, <code>nms_iou=0.70</code>, <code>seed=42</code>; tính <code>mAP50/50-95</code> chuẩn COCO 101 điểm (<code>conf &gt;= 0.001</code>, khớp GT 1-1). <strong>Frozen Test (<code>1,463</code> ảnh)</strong> khóa cứng và chỉ mở <strong>1 lần duy nhất</strong> (<code>--confirm-frozen-test</code>).</li>
    </ul>
    <table>
      <thead>
        <tr>
          <th>Exp &amp; Mô hình (HF)</th>
          <th class="num">Size</th>
          <th class="num">P / R</th>
          <th class="num">F1</th>
          <th class="num">mAP50</th>
          <th class="num">E2E FPS</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><code>E01</code> YOLOv8n (<code>rabahdev</code>)</td>
          <td class="num">5.9 MB</td>
          <td class="num">0.41 / 0.44</td>
          <td class="num">0.4277</td>
          <td class="num">0.3181</td>
          <td class="num">42.53</td>
        </tr>
        <tr class="hl">
          <td><code>E02</code> YOLO11s (<code>leeyunjai</code>)</td>
          <td class="num">18.3 MB</td>
          <td class="num">0.43 / 0.56</td>
          <td class="num">0.4892</td>
          <td class="num">0.4319</td>
          <td class="num">38.95</td>
        </tr>
      </tbody>
    </table>
    <ul>
      <li><strong>Lý do chọn <code>E02</code> (<code>YOLO11s</code>):</strong> Vượt trội toàn diện trên Val (<code>+0.1138 mAP50</code>, <code>fire AP50 = 0.4158</code> vs <code>0.1463</code>), chỉ dùng <code>130 MB</code> VRAM (<code>1.06%</code> của <code>12 GB</code>), vượt chuẩn thực <code>30 FPS</code>. <em>(Kho 1 lớp bị loại trước đánh giá).</em></li>
    </ul>
  </div>
</div>

<div class="fig-box">
  <img src="{fig1}" alt="Hình 1: Độ chính xác và hiệu năng phần cứng" />
  <div class="fig-cap">
    <strong>Hình 1:</strong> <em>(a)</em> Tiến trình cải thiện từ <code>E01</code> (Val) đến kiểm chứng 1 lần trên <strong>Frozen Test (<code>1,463</code> ảnh, <code>1,511</code> GT)</strong>: <code>E02</code> (<code>773 TP / 1,077 FP / 738 FN</code>, <code>F1=0.4600</code>) → <code>E03</code> (<code>1,244 / 236 / 267</code>, <code>F1=0.8318</code>) → <strong><code>E04</code> Val-Locked <code>0.40/0.35</code></strong> (<code>1,218 / 165 / 293</code>, <strong><code>P=0.8807, R=0.8061, F1=0.8417</code></strong>); độ lệch Val→Test chỉ <code>-0.0076 mAP50</code>. <em>(b)</em> Đo chuẩn thực tế <code>scripts/run_benchmark.py</code> (<code>CUDA sync + pynvml</code>): <code>RTX 3060</code> đạt <code>17.33 ms</code> model / <code>25.67 ms</code> E2E (<code>36.7%</code> Util, <code>60°C</code>, <code>59.5 W</code>, <code>1.44 GB</code> RAM); trên 7 video đạt <code>35.03 FPS</code> (<code>162 MB</code> VRAM, <code>52.3 W</code>); <strong>ước tính <code>i9-12th + RTX 3080 Ti</code></strong> dựa trên <code>2.86×</code> nhân CUDA (<code>10,240</code> vs <code>3,584</code>), <code>2.53×</code> băng thông (<code>912</code> vs <code>360 GB/s</code>), hệ số tăng tốc <code>batch=1</code> <code>~1.9–2.3×</code> và giải mã CPU giảm <code>7.8→3.5–4.5 ms</code> → <strong><code>~75–95 FPS</code> E2E</strong>.
  </div>
</div>

<h2><span class="sec-num">3</span> Phân Tích Lỗi <code>E02 → E03/E04</code> &amp; So Sánh Phương Pháp Cải Thiện</h2>

<div class="fig-box">
  <img src="{fig2}" alt="Hình 2: Giảm lỗi FP và FN theo nguyên nhân gốc" />
  <div class="fig-cap">
    <strong>Hình 2:</strong> Phân rã nguyên nhân lỗi trên Validation (<code>1,488</code> ảnh, <code>1,551</code> GT). Trên <code>E02</code>, lệch khung khói (<code>47%</code>) và nhiễu nền/ánh sáng chiếm ưu thế (<code>50.2%</code> FP ở dải <code>[0.25, 0.40)</code>). <code>E03</code> cắt <code>-96.5%</code> FP ánh sáng nhân tạo, <code>-98.3%</code> FP tương phản thấp, <code>-87.7%</code> FP nền phức tạp; <code>E04</code> cắt tiếp FP xuống <code>180</code> (Val) / <code>165</code> (Test). Tuy nhiên vật thể nhỏ/xa tăng nhẹ tỷ trọng FN: trên Frozen Test, nhóm cỡ trung bình (<code>32²–96² px²</code>) tăng <code>2.8× mAP50</code> (<code>0.164→0.467</code>) nhưng <strong>lửa siêu nhỏ <code>&lt; 32² px²</code> đạt <code>0/51</code> TP</strong> ở <code>640px</code>.
  </div>
</div>

<table>
  <thead>
    <tr>
      <th style="width:23%">Phương pháp cải thiện</th>
      <th style="width:23%">Chi phí &amp; Độ trễ chạy</th>
      <th style="width:20%">Thời gian thực hiện</th>
      <th style="width:34%">Hiệu quả kỳ vọng &amp; thực tế đạt được</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong><code>E03</code> — Tinh chỉnh miền</strong> <em>(Fine-Tuning)</em></td>
      <td>GPU cục bộ (<code>4.36 GB</code> VRAM), <code>0</code> phí nhãn, <strong><code>0 ms</code></strong> trễ thêm</td>
      <td><code>74.69 phút</code> (<code>30</code> ep, <code>batch=16</code>, <code>640px</code>, <code>AdamW</code>)</td>
      <td><strong>Chính (CCTV):</strong> Val <code>mAP50</code> <code>0.4319→0.8565</code>, Test <code>0.4036→0.8489</code>; giảm <code>-78.3%</code> FP &amp; <code>-63.9%</code> FN trên Val.</td>
    </tr>
    <tr>
      <td><strong><code>E04</code> — Chỉnh ngưỡng theo lớp</strong> <em>(Val-only)</em></td>
      <td><strong>~0</strong> (lọc hậu xử lý vô hướng, <strong><code>0 ms</code></strong> trễ thêm)</td>
      <td><code>&lt; 1 phút</code> (quét <code>289</code> cặp trên Val)</td>
      <td><strong>Bổ trợ:</strong> Chốt <code>fire=0.40 / smoke=0.35</code>, cắt thêm <code>-26.8%</code> FP (Val) &amp; <code>-30.1%</code> FP (Test: <code>236→165</code>), Test <code>F1 = 0.8417</code>.</td>
    </tr>
    <tr class="hl">
      <td><strong><code>E05</code> — Làm mượt nhân quả</strong> <em>(Temporal)</em></td>
      <td><strong>~0</strong> (<code>k-of-n 5/10</code> + hysteresis <code>0.20</code> + cooldown <code>5s</code>)</td>
      <td><code>&lt; 1 phút</code> (<code>9,239</code> khung hình video)</td>
      <td><strong>Luồng video:</strong> Nâng Frame F1 <code>0.8173→0.8323</code>, cắt <code>-41.4%</code> đến <code>-72.4%</code> cụm FP giả, xóa <code>100%</code> FP lửa <code>phone4</code>.</td>
    </tr>
  </tbody>
</table>

<!-- ==================== PAGE 2 ==================== -->
<div class="page-break"></div>

<div class="p2-header">
  <span><strong>ORBRO-Fire-Smoke-Detection-A1</strong> — Báo Cáo Kỹ Thuật Task A1 (Trang 2/2)</span>
  <span>Đánh giá 7 Video Thực Tế · Minh Họa Lỗi &amp; Cải Thiện · Hạn Chế &amp; Lộ Trình</span>
</div>

<h2><span class="sec-num">4</span> Đánh Giá Trên 7 Video Thực Tế (<code>Video_AI/a1_fire</code>) &amp; Làm Mượt Thời Gian (<code>E05</code>)</h2>

<table>
  <thead>
    <tr>
      <th>Cấu hình đánh giá (<code>9,239</code> khung hình, <code>11</code> sự kiện GT)</th>
      <th class="num">Frame P</th>
      <th class="num">Frame R</th>
      <th class="num">Frame F1</th>
      <th class="num">Neg FP (FPR)</th>
      <th class="num">Spurious FP Segs</th>
      <th class="num">Tổng Segs</th>
      <th class="num">Onset Delay</th>
      <th class="num">Any-Hazard F1</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>E02_baseline_single_frame</code> (<code>0.25 / 0.25</code>)</td>
      <td class="num">0.8844</td>
      <td class="num">0.7596</td>
      <td class="num">0.8173</td>
      <td class="num">875 (9.06%)</td>
      <td class="num">145</td>
      <td class="num">676</td>
      <td class="num">4.67s</td>
      <td class="num">0.8588</td>
    </tr>
    <tr>
      <td><code>E05_E02_consecutive_3</code> (lọc nghiêm ngặt)</td>
      <td class="num"><strong>0.8984</strong></td>
      <td class="num">0.6982</td>
      <td class="num">0.7857</td>
      <td class="num"><strong>696 (7.20%)</strong></td>
      <td class="num"><strong>40 (-72.4%)</strong></td>
      <td class="num"><strong>264 (-60.9%)</strong></td>
      <td class="num">5.43s</td>
      <td class="num">0.8228</td>
    </tr>
    <tr class="hl">
      <td><code>E05_E02_k_of_n_5_of_10</code> <em>(Cấu hình chọn)</em></td>
      <td class="num">0.8976</td>
      <td class="num"><strong>0.7759</strong></td>
      <td class="num"><strong>0.8323</strong></td>
      <td class="num">780 (8.07%)</td>
      <td class="num">85 (-41.4%)</td>
      <td class="num">466</td>
      <td class="num">5.43s</td>
      <td class="num"><strong>0.8708</strong></td>
    </tr>
    <tr>
      <td><code>E04_finetuned_single_frame</code> (<code>0.40 / 0.35</code>)</td>
      <td class="num">0.7166</td>
      <td class="num">0.0510</td>
      <td class="num">0.0953</td>
      <td class="num">178 (1.84%)</td>
      <td class="num">7</td>
      <td class="num">105</td>
      <td class="num">1.08s</td>
      <td class="num">0.1054</td>
    </tr>
  </tbody>
</table>

<div class="fig-box">
  <img src="{fig3}" alt="Hình 3: Biểu đồ dòng thời gian 7 video thực tế" />
  <div class="fig-cap">
    <strong>Hình 3:</strong> Phân đoạn cháy/khói phát hiện được so với mốc GT trên 7 video thực tế. <strong>Các phân đoạn chính (<code>E05 k_of_n_5_of_10</code>):</strong> <code>factory1</code> (<code>fire 4.29–8.04s</code>, <code>smoke 5.50–8.04s</code>, <code>0</code> FP sạch), <code>factory2</code> (<code>smoke 2.96–8.04s</code>, <code>fire 4.42–8.04s</code>, <code>0</code> FP sạch), <code>factory3</code> (<code>smoke 11.96–15.04s</code> — xóa sạch <code>12</code> khung FP khói <code>0–1.2s</code>; <code>fire 4.54–15.04s</code> gồm FP áo phản quang cam <code>4.38–11.25s</code>), <code>phone1–3</code> (<code>E05</code> bám <code>97.5%</code> lửa trên <code>phone1</code>, <code>E04</code> tụt Recall chỉ kích hoạt <code>0.4–1.2s</code>/clip), <code>phone4</code> (<code>fire = None</code> — xóa <strong>100%</strong> <code>8</code> cụm FP lửa <code>9.34–13.54s</code>, giữ <code>smoke 0.17–26.60s</code>).
  </div>
</div>

<h2><span class="sec-num">5</span> Minh Họa Trực Quan Trường Hợp Lỗi &amp; Hiệu Quả Cải Thiện</h2>

<div class="fig-box">
  <img src="{fig4}" alt="Hình 4: Minh họa trực quan các trường hợp lỗi và hiệu quả E05" />
  <div class="fig-cap">
    <strong>Hình 4:</strong> Bằng chứng trực quan trích xuất trực tiếp từ video thực tế &amp; video demo đối chiếu (<code>results/demo_videos/*_compare_E02_vs_E05.mp4</code>): <em>(a)</em> Báo động giả áo phản quang cam trên <code>factory3</code> (<code>fire 0.56</code>) xảy ra trên cả <code>E02</code> &amp; <code>E04</code>; <em>(b)</em> &amp; <em>(c)</em> Bộ lọc thời gian <code>E05</code> triệt tiêu tức thời nhiễu khói đơn khung đầu clip <code>factory3</code> và xóa sạch <code>100%</code> báo động lửa giả trên nền tro khói <code>phone4</code> (nhãn xanh <code>FILTERED FP</code>); <em>(d)</em> Minh chứng rõ rệt hiện tượng quên miền OOD trên <code>phone1</code>: <code>E02</code> phát hiện tốt ngọn lửa dọc cận cảnh (<code>0.50</code>) trong khi <code>E03/E04</code> bỏ sót hoàn toàn (<code>FN</code>).
  </div>
</div>

<h2><span class="sec-num">6</span> Hạn Chế Chính &amp; Lộ Trình Cải Thiện Tiếp Theo</h2>

<div class="lim-grid">
  <div class="lim-card">
    <div class="lt">1. Lệch miền OOD / Quên thảm khốc khi tinh chỉnh đơn miền</div>
    <code>E03/E04</code> đạt <code>mAP50 = 0.8489</code> trên Frozen Test CCTV nhưng tụt Recall nặng trên video điện thoại dọc ngoài trời (<code>phone1–3</code>, <code>Frame R = 0.0510</code>). <strong>Giải pháp:</strong> Tinh chỉnh hỗn hợp đa miền (trộn <code>30%</code> D-Fire/cận cảnh + <code>70%</code> CCTV), hạ <code>lr0 &lt;= 0.001</code> hoặc đóng băng một phần backbone.
  </div>
  <div class="lim-card amber">
    <div class="lt">2. Thiếu mẫu âm công nghiệp khó (<code>0%</code> negative samples)</div>
    Gây báo động giả bền vững trên áo phản quang cam (<code>factory3</code>) và vệt sơn vàng ngoài trời (<code>phone3</code>, <code>0–28s</code>). <strong>Giải pháp:</strong> Bổ sung <code>10–20%</code> khung hình nền sạch chứa PPE cam/vàng, đèn cao áp nhà xưởng, tia hàn và mặt trời phản chiếu.
  </div>
  <div class="lim-card blue">
    <div class="lt">3. Giới hạn lửa siêu nhỏ (<code>&lt; 32² px²</code>: <code>0/51</code> TP ở <code>640px</code>)</div>
    Đám cháy mới bùng phát xa camera bị nén xuống <code>&lt; 10.7 px</code> nên không tạo đặc trưng đủ mạnh ở đầu vào <code>640px</code>. <strong>Giải pháp:</strong> Huấn luyện ở độ phân giải <code>imgsz = 960</code> hoặc áp dụng suy luận chia ô (<code>SAHI</code>) cho các camera giám sát góc rộng.
  </div>
  <div class="lim-card teal">
    <div class="lt">4. Nhất quán nhãn khói <code>_FL_</code> &amp; Tối ưu triển khai sản xuất</div>
    Clip lửa <code>_FL_</code> bỏ trống nhãn khói đen khiến <code>E04</code> ức chế khói khi có lửa (<code>factory1</code>). <strong>Giải pháp:</strong> Gán bổ sung nhãn <code>smoke</code> đồng bộ, chuyển trọng số nền sang giấy phép thương mại rõ ràng, và xuất <strong>TensorRT FP16 + giải mã NVDEC</strong> (giải mã CPU hiện chiếm <code>~30–40%</code> độ trễ E2E).
  </div>
</div>

<div class="footer-box">
  <strong>Tài liệu đính kèm đầy đủ:</strong> Báo cáo kỹ thuật chuyên sâu (<code>reports/A1_Report_VI.md</code>) · Hướng dẫn cài đặt &amp; tái lập (<code>README.md</code>) · Nhật ký &amp; đánh giá sử dụng AI (<code>reports/AI_Usage_Log.md</code>, <code>reports/AI_Retrospective.md</code>) · Danh sách nguồn trích dẫn &amp; URL (<code>reports/References.md</code>) · <code>4</code> video demo đối chiếu trực tiếp <code>E02</code> vs <code>E05</code> (<code>results/demo_videos/*_compare_E02_vs_E05.mp4</code>) · Mã nguồn tái lập 4 biểu đồ (<code>scripts/build_2page_report_assets.py</code>, <code>scripts/render_2page_pdf.py</code>) · <code>37/37</code> unit tests (<code>pytest</code>).
</div>
"""


def build_body_en(fig1: str, fig2: str, fig3: str, fig4: str) -> str:
    return f"""
<!-- ==================== PAGE 1 ==================== -->
<div class="banner">
  <h1>Task A1 Technical Report — Improving Fire &amp; Smoke Detection in Video</h1>
  <div class="meta">
    <strong>Project:</strong> <code>ORBRO-Fire-Smoke-Detection-A1</code> &nbsp;|&nbsp; <strong>Assignment:</strong> A1 (ORBRO Vina AI Engineer Assessment) &nbsp;|&nbsp; <strong>Date:</strong> <code>2026-12-09</code><br/>
    <strong>Measured Hardware:</strong> Windows 11 · <code>Intel Core i5-10400F</code> (6C/12T) · <code>15.93 GB</code> RAM · <code>NVIDIA GeForce RTX 3060 (12 GB)</code> · Driver <code>610.88</code> · CUDA <code>12.6</code> · PyTorch <code>2.14.1+cu126</code> · Ultralytics <code>8.4.117</code> (<code>Python 3.14.5</code>)
  </div>
</div>

<div class="kpi-row">
  <div class="kpi">
    <div class="val">0.8489 <span>(2.10×)</span></div>
    <div class="lbl"><strong>Frozen Test mAP50</strong> (<code>1,463</code> imgs)<br/>mAP50-95: <code>0.5871</code> (<code>3.23× E02</code>)</div>
  </div>
  <div class="kpi blue">
    <div class="val">-84.7% <span>FP</span></div>
    <div class="lbl"><strong>False Positives Cut</strong> (<code>1,077→165</code>)<br/><code>E04</code> Val-Locked · <code>0</code> class swaps</div>
  </div>
  <div class="kpi navy">
    <div class="val">38.9 / 35.0 <span>FPS</span></div>
    <div class="lbl"><strong>E2E RTX 3060</strong> (Image / 7 Videos)<br/><code>130 MB</code> VRAM · <code>~75–95 FPS</code> 3080 Ti</div>
  </div>
  <div class="kpi amber">
    <div class="val">-41.4% <span>~ -72.4%</span></div>
    <div class="lbl"><strong>Spurious Video FP</strong> (<code>E05</code>)<br/>Frame F1 <code>0.8323</code> · 100% <code>phone4</code> fire FP cut</div>
  </div>
</div>

<div class="two-col">
  <div>
    <h2><span class="sec-num">1</span> Dataset Analysis &amp; Leakage Prevention</h2>
    <ul>
      <li><strong>2-Class CCTV Dataset (<code>0: fire</code>, <code>1: smoke</code>):</strong> <strong><code>11,979</code></strong> valid image–label pairs (<code>12,411</code> boxes: <code>50.5%</code> fire / <code>49.5%</code> smoke; <code>28</code> unlabeled images dropped; <strong><code>0%</code> negative samples</strong>). <code>87.1%</code> Full HD <code>1920×1080</code>. Strong scale gap: <code>fire</code> is compact (median <code>1.32%</code> area; <code>281</code> boxes <code>&lt; 32² px²</code>), while <code>smoke</code> is wide (median <code>40.0%</code>, <code>p95 = 92.7%</code>).</li>
      <li><strong>Zero-Leakage Sequence Splitting:</strong> Raw audit found <code>5,390</code> near-duplicate pairs (<code>dHash &lt;= 3</code>, <code>98.7–99.7%</code> same-camera precision) crossing Train/Val. Images were grouped atomically by video + <code>SHA-256</code> + <code>dHash &lt;= 3</code> into <code>3,735</code> clusters and split into <strong><code>9,028</code> Train / <code>1,488</code> Val / <code>1,463</code> Frozen Test</strong> — verified <strong><code>0</code> leakage</strong>.</li>
      <li><strong>7 Real-World Videos (<code>Video_AI/a1_fire</code>):</strong> <code>3</code> factory CCTV H.264 <code>1080p@24fps</code> clips (<code>factory1–3</code>, <code>31.1s</code>) + <code>4</code> vertical handheld HEVC <code>1080×1920@30fps</code> clips (<code>phone1–4</code>, <code>283.1s</code>); <strong><code>9,239</code> frames (<code>314.24s</code>)</strong>, <code>11</code> visually verified GT events.</li>
    </ul>
  </div>

  <div>
    <h2><span class="sec-num">2</span> Evaluation Protocol &amp; Model Selection</h2>
    <ul>
      <li><strong>Standardized Protocol:</strong> Fixed <code>640×640</code>, <code>batch=1</code>, <code>conf=0.25</code>, <code>eval_iou=0.50</code>, <code>nms_iou=0.70</code>, <code>seed=42</code>; COCO 101-pt <code>mAP50/50-95</code> (<code>conf &gt;= 0.001</code>, 1-to-1 GT match). <strong>Frozen Test (<code>1,463</code> images)</strong> stayed locked and ran <strong>once only</strong> (<code>--confirm-frozen-test</code>).</li>
    </ul>
    <table>
      <thead>
        <tr>
          <th>Exp &amp; Model (HF)</th>
          <th class="num">Size</th>
          <th class="num">P / R</th>
          <th class="num">F1</th>
          <th class="num">mAP50</th>
          <th class="num">E2E FPS</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><code>E01</code> YOLOv8n (<code>rabahdev</code>)</td>
          <td class="num">5.9 MB</td>
          <td class="num">0.41 / 0.44</td>
          <td class="num">0.4277</td>
          <td class="num">0.3181</td>
          <td class="num">42.53</td>
        </tr>
        <tr class="hl">
          <td><code>E02</code> YOLO11s (<code>leeyunjai</code>)</td>
          <td class="num">18.3 MB</td>
          <td class="num">0.43 / 0.56</td>
          <td class="num">0.4892</td>
          <td class="num">0.4319</td>
          <td class="num">38.95</td>
        </tr>
      </tbody>
    </table>
    <ul>
      <li><strong>Why <code>E02</code> (<code>YOLO11s</code>):</strong> Dominates every Val metric (<code>+0.1138 mAP50</code>, <code>fire AP50 = 0.4158</code> vs <code>0.1463</code>) while using just <code>130 MB</code> VRAM (<code>1.06%</code> of <code>12 GB</code>) and exceeding real-time <code>30 FPS</code>. <em>(1-class repos excluded upfront).</em></li>
    </ul>
  </div>
</div>

<div class="fig-box">
  <img src="{fig1}" alt="Figure 1: Accuracy Progression and Hardware Throughput" />
  <div class="fig-cap">
    <strong>Figure 1:</strong> <em>(a)</em> Progression from <code>E01</code> (Val) to one-time <strong>Frozen Test (<code>1,463</code> images, <code>1,511</code> GT)</strong>: <code>E02</code> (<code>773 TP / 1,077 FP / 738 FN</code>, <code>F1=0.4600</code>) → <code>E03</code> (<code>1,244 / 236 / 267</code>, <code>F1=0.8318</code>) → <strong><code>E04</code> Val-Locked <code>0.40/0.35</code></strong> (<code>1,218 / 165 / 293</code>, <strong><code>P=0.8807, R=0.8061, F1=0.8417</code></strong>); Val→Test drift is only <code>-0.0076 mAP50</code>. <em>(b)</em> Hardware benchmark via <code>scripts/run_benchmark.py</code> (<code>CUDA sync + pynvml</code>): <code>RTX 3060</code> runs <code>17.33 ms</code> model / <code>25.67 ms</code> E2E (<code>36.7%</code> Util, <code>60°C</code>, <code>59.5 W</code>, <code>1.44 GB</code> RAM); 7 videos reach <code>35.03 FPS</code> (<code>162 MB</code> VRAM, <code>52.3 W</code>); <strong><code>i9-12th + RTX 3080 Ti</code> estimate</strong> scales from <code>2.86×</code> CUDA cores (<code>10,240</code> vs <code>3,584</code>), <code>2.53×</code> bandwidth (<code>912</code> vs <code>360 GB/s</code>), <code>~1.9–2.3×</code> <code>batch=1</code> kernel efficiency, and CPU decode dropping <code>7.8→3.5–4.5 ms</code> → <strong><code>~75–95 FPS</code> E2E</strong>.
  </div>
</div>

<h2><span class="sec-num">3</span> Failure Analysis (<code>E02 → E03/E04</code>) &amp; Improvement Strategy Comparison</h2>

<div class="fig-box">
  <img src="{fig2}" alt="Figure 2: FP and FN Root-Cause Reduction" />
  <div class="fig-cap">
    <strong>Figure 2:</strong> Validation error breakdown (<code>1,488</code> images, <code>1,551</code> GT). On <code>E02</code>, smoke localization shift (<code>47%</code>) and lighting/background clutter dominated (<code>50.2%</code> FP in <code>[0.25, 0.40)</code>). <code>E03</code> cuts artificial-lighting FP by <code>-96.5%</code>, low-contrast FP by <code>-98.3%</code>, and clutter FP by <code>-87.7%</code>; <code>E04</code> trims FP further to <code>180</code> (Val) / <code>165</code> (Test). Small/distant objects remain the core FN bottleneck: on Frozen Test, medium boxes (<code>32²–96² px²</code>) jumped <code>2.8× mAP50</code> (<code>0.164→0.467</code>), but <strong>micro-fires <code>&lt; 32² px²</code> scored <code>0/51</code> TP</strong> at <code>640px</code>.
  </div>
</div>

<table>
  <thead>
    <tr>
      <th style="width:23%">Improvement Method</th>
      <th style="width:23%">Cost &amp; Runtime Latency</th>
      <th style="width:20%">Execution Time</th>
      <th style="width:34%">Expected &amp; Verified Impact</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong><code>E03</code> — Domain Fine-Tuning</strong></td>
      <td>Local GPU (<code>4.36 GB</code> VRAM), <code>$0</code> labels, <strong><code>0 ms</code></strong> added latency</td>
      <td><code>74.69 min</code> (<code>30</code> ep, <code>batch=16</code>, <code>640px</code>, <code>AdamW</code>)</td>
      <td><strong>Primary (CCTV):</strong> Val <code>mAP50</code> <code>0.4319→0.8565</code>, Test <code>0.4036→0.8489</code>; cuts <code>-78.3%</code> FP &amp; <code>-63.9%</code> FN on Val.</td>
    </tr>
    <tr>
      <td><strong><code>E04</code> — Per-Class Thresholds</strong> <em>(Val-only)</em></td>
      <td><strong>~0</strong> (scalar post-filter, <strong><code>0 ms</code></strong> added latency)</td>
      <td><code>&lt; 1 min</code> (<code>289</code> pairs swept on Val)</td>
      <td><strong>Complementary:</strong> Locked <code>fire=0.40 / smoke=0.35</code>, cuts extra <code>-26.8%</code> Val FP &amp; <code>-30.1%</code> Test FP (<code>236→165</code>), Test <code>F1 = 0.8417</code>.</td>
    </tr>
    <tr class="hl">
      <td><strong><code>E05</code> — Causal Temporal Filter</strong></td>
      <td><strong>~0</strong> (<code>k-of-n 5/10</code> + hysteresis <code>0.20</code> + <code>5s</code> cooldown)</td>
      <td><code>&lt; 1 min</code> (<code>9,239</code> video frames)</td>
      <td><strong>Video Stream:</strong> Lifts Frame F1 <code>0.8173→0.8323</code>, cuts <code>-41.4%</code> to <code>-72.4%</code> spurious FP segs, removes <code>100%</code> <code>phone4</code> fire FP.</td>
    </tr>
  </tbody>
</table>

<!-- ==================== PAGE 2 ==================== -->
<div class="page-break"></div>

<div class="p2-header">
  <span><strong>ORBRO-Fire-Smoke-Detection-A1</strong> — Task A1 Technical Report (Page 2/2)</span>
  <span>Real-World 7-Video Evaluation · Visual Failure Evidence · Limitations &amp; Roadmap</span>
</div>

<h2><span class="sec-num">4</span> Real-World 7-Video Evaluation (<code>Video_AI/a1_fire</code>) &amp; Temporal Smoothing (<code>E05</code>)</h2>

<table>
  <thead>
    <tr>
      <th>Configuration (<code>9,239</code> frames, <code>11</code> GT events)</th>
      <th class="num">Frame P</th>
      <th class="num">Frame R</th>
      <th class="num">Frame F1</th>
      <th class="num">Neg FP (FPR)</th>
      <th class="num">Spurious FP Segs</th>
      <th class="num">Total Segs</th>
      <th class="num">Onset Delay</th>
      <th class="num">Any-Hazard F1</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>E02_baseline_single_frame</code> (<code>0.25 / 0.25</code>)</td>
      <td class="num">0.8844</td>
      <td class="num">0.7596</td>
      <td class="num">0.8173</td>
      <td class="num">875 (9.06%)</td>
      <td class="num">145</td>
      <td class="num">676</td>
      <td class="num">4.67s</td>
      <td class="num">0.8588</td>
    </tr>
    <tr>
      <td><code>E05_E02_consecutive_3</code> (strict filter)</td>
      <td class="num"><strong>0.8984</strong></td>
      <td class="num">0.6982</td>
      <td class="num">0.7857</td>
      <td class="num"><strong>696 (7.20%)</strong></td>
      <td class="num"><strong>40 (-72.4%)</strong></td>
      <td class="num"><strong>264 (-60.9%)</strong></td>
      <td class="num">5.43s</td>
      <td class="num">0.8228</td>
    </tr>
    <tr class="hl">
      <td><code>E05_E02_k_of_n_5_of_10</code> <em>(Selected)</em></td>
      <td class="num">0.8976</td>
      <td class="num"><strong>0.7759</strong></td>
      <td class="num"><strong>0.8323</strong></td>
      <td class="num">780 (8.07%)</td>
      <td class="num">85 (-41.4%)</td>
      <td class="num">466</td>
      <td class="num">5.43s</td>
      <td class="num"><strong>0.8708</strong></td>
    </tr>
    <tr>
      <td><code>E04_finetuned_single_frame</code> (<code>0.40 / 0.35</code>)</td>
      <td class="num">0.7166</td>
      <td class="num">0.0510</td>
      <td class="num">0.0953</td>
      <td class="num">178 (1.84%)</td>
      <td class="num">7</td>
      <td class="num">105</td>
      <td class="num">1.08s</td>
      <td class="num">0.1054</td>
    </tr>
  </tbody>
</table>

<div class="fig-box">
  <img src="{fig3}" alt="Figure 3: 7-Video Segment Detection Timelines" />
  <div class="fig-cap">
    <strong>Figure 3:</strong> Detected fire/smoke segments vs GT across all 7 videos. <strong>Key segments (<code>E05 k_of_n_5_of_10</code>):</strong> <code>factory1</code> (<code>fire 4.29–8.04s</code>, <code>smoke 5.50–8.04s</code>, <code>0</code> clean-bg FP), <code>factory2</code> (<code>smoke 2.96–8.04s</code>, <code>fire 4.42–8.04s</code>, <code>0</code> clean-bg FP), <code>factory3</code> (<code>smoke 11.96–15.04s</code> — cleared all <code>12</code> early <code>0–1.2s</code> smoke FP frames; <code>fire 4.54–15.04s</code> includes orange PPE vest FP <code>4.38–11.25s</code>), <code>phone1–3</code> (<code>E05</code> tracks <code>97.5%</code> fire on <code>phone1</code>; <code>E04</code> collapses to <code>0.4–1.2s</code>/clip), <code>phone4</code> (<code>fire = None</code> — removed <strong>100%</strong> of <code>8</code> fire FP bursts <code>9.34–13.54s</code>, retained <code>smoke 0.17–26.60s</code>).
  </div>
</div>

<h2><span class="sec-num">5</span> Visual Evidence: Failure Cases &amp; Improvement Effects</h2>

<div class="fig-box">
  <img src="{fig4}" alt="Figure 4: Real-Frame Visual Evidence Strip" />
  <div class="fig-cap">
    <strong>Figure 4:</strong> Real camera frames extracted directly from evaluation clips &amp; side-by-side demos (<code>results/demo_videos/*_compare_E02_vs_E05.mp4</code>): <em>(a)</em> Orange reflective PPE vest false positive on <code>factory3</code> (<code>fire 0.56</code>) affecting both <code>E02</code> &amp; <code>E04</code>; <em>(b)</em> &amp; <em>(c)</em> Causal temporal filter <code>E05</code> suppresses single-frame early smoke spikes on <code>factory3</code> and eliminates <code>100%</code> of hallucinated fire alerts on the smoke-only <code>phone4</code> scene (green <code>FILTERED FP</code> badge); <em>(d)</em> Clear visual proof of OOD catastrophic forgetting on <code>phone1</code>: <code>E02</code> tracks the close-up vertical flame (<code>0.50</code>) while <code>E03/E04</code> misses it completely (<code>FN</code>).
  </div>
</div>

<h2><span class="sec-num">6</span> Key Limitations &amp; Next-Step Improvement Roadmap</h2>

<div class="lim-grid">
  <div class="lim-card">
    <div class="lt">1. OOD Domain Shift / Catastrophic Forgetting (Single-Domain Tuning)</div>
    <code>E03/E04</code> reaches <code>mAP50 = 0.8489</code> on CCTV Frozen Test but drops sharply in Recall on outdoor vertical phone clips (<code>phone1–3</code>, <code>Frame R = 0.0510</code>). <strong>Solution:</strong> Multi-domain fine-tuning (mix <code>30%</code> D-Fire/close-up + <code>70%</code> CCTV), lower <code>lr0 &lt;= 0.001</code>, or freeze early backbone layers.
  </div>
  <div class="lim-card amber">
    <div class="lt">2. Lack of Hard Industrial Negative Samples (<code>0%</code> Negatives)</div>
    Causes persistent false alarms on orange reflective PPE vests (<code>factory3</code>) and yellow outdoor road paint (<code>phone3</code>, <code>0–28s</code>). <strong>Solution:</strong> Curate <code>10–20%</code> clean background frames containing orange/yellow PPE, industrial lamps, welding arcs, and solar glare.
  </div>
  <div class="lim-card blue">
    <div class="lt">3. Micro-Fire Resolution Limit (<code>&lt; 32² px²</code>: <code>0/51</code> TP at <code>640px</code>)</div>
    Distant early ignition boxes downscale below <code>10.7 px</code> at <code>640px</code> input, losing discriminative flame texture. <strong>Solution:</strong> Fine-tune at <code>imgsz = 960</code> or apply sliced tiled inference (<code>SAHI</code>) on wide-angle surveillance feeds.
  </div>
  <div class="lim-card teal">
    <div class="lt">4. <code>_FL_</code> Smoke Label Consistency &amp; Production Deployment</div>
    Unannotated dark smoke in <code>_FL_</code> fire clips causes <code>E04</code> to suppress smoke alongside fire (<code>factory1</code>). <strong>Solution:</strong> Harmonize <code>smoke</code> labels across <code>_FL_</code> clips, swap base weights to an explicit commercial license, and deploy <strong>TensorRT FP16 + NVDEC decode</strong> (CPU decode is <code>~30–40%</code> of E2E latency).
  </div>
</div>

<div class="footer-box">
  <strong>Full Accompanying Deliverables:</strong> Detailed Technical Report (<code>reports/A1_Report_VI.md</code>) · Reproduction Guide (<code>README.md</code>) · AI Usage Log &amp; Retrospective (<code>reports/AI_Usage_Log.md</code>, <code>reports/AI_Retrospective.md</code>) · Verified Citations &amp; URLs (<code>reports/References.md</code>) · <code>4</code> side-by-side <code>E02</code> vs <code>E05</code> demo videos (<code>results/demo_videos/*_compare_E02_vs_E05.mp4</code>) · Reproducible figure/PDF scripts (<code>scripts/build_2page_report_assets.py</code>, <code>scripts/render_2page_pdf.py</code>) · <code>37/37</code> passing unit tests (<code>pytest</code>).
</div>
"""


def build_body_ko(fig1: str, fig2: str, fig3: str, fig4: str) -> str:
    return f"""
<!-- ==================== PAGE 1 ==================== -->
<div class="banner">
  <h1>Task A1 기술 보고서 — 영상 기반 화재 및 연기 탐지 성능 개선</h1>
  <div class="meta">
    <strong>프로젝트:</strong> <code>ORBRO-Fire-Smoke-Detection-A1</code> &nbsp;|&nbsp; <strong>과제:</strong> A1 (ORBRO Vina AI Engineer 기술 과제) &nbsp;|&nbsp; <strong>작성일:</strong> <code>2026-12-09</code><br/>
    <strong>실측 하드웨어:</strong> Windows 11 · <code>Intel Core i5-10400F</code> (6C/12T) · <code>15.93 GB</code> RAM · <code>NVIDIA GeForce RTX 3060 (12 GB)</code> · Driver <code>610.88</code> · CUDA <code>12.6</code> · PyTorch <code>2.14.1+cu126</code> · Ultralytics <code>8.4.117</code> (<code>Python 3.14.5</code>)
  </div>
</div>

<div class="kpi-row">
  <div class="kpi">
    <div class="val">0.8489 <span>(2.10×)</span></div>
    <div class="lbl"><strong>Frozen Test mAP50</strong> (<code>1,463</code>장)<br/>mAP50-95: <code>0.5871</code> (<code>3.23× E02</code>)</div>
  </div>
  <div class="kpi blue">
    <div class="val">-84.7% <span>FP</span></div>
    <div class="lbl"><strong>오탐(FP) 감축</strong> (<code>1,077→165</code>)<br/><code>E04</code> Val 고정 · 클래스 혼동 <code>0</code>건</div>
  </div>
  <div class="kpi navy">
    <div class="val">38.9 / 35.0 <span>FPS</span></div>
    <div class="lbl"><strong>RTX 3060 E2E</strong> (이미지 / 영상 7개)<br/><code>130 MB</code> VRAM · 3080 Ti <code>~75–95 FPS</code></div>
  </div>
  <div class="kpi amber">
    <div class="val">-41.4% <span>~ -72.4%</span></div>
    <div class="lbl"><strong>영상 허위 구간 감축</strong> (<code>E05</code>)<br/>Frame F1 <code>0.8323</code> · <code>phone4</code> 화염 FP 100% 제거</div>
  </div>
</div>

<div class="two-col">
  <div>
    <h2><span class="sec-num">1</span> 데이터셋 분석 및 누수(Leakage) 방지</h2>
    <ul>
      <li><strong>2클래스 CCTV 이미지 (<code>0: fire</code>, <code>1: smoke</code>):</strong> 유효 이미지–라벨 <strong><code>11,979</code>장</strong> (<code>12,411</code> 박스: <code>fire 50.5%</code> / <code>smoke 49.5%</code>; 라벨 누락 <code>28</code>장 제거; <strong>부정 샘플 <code>0%</code></strong>). <code>87.1%</code> Full HD <code>1920×1080</code>. 크기 편차 뚜렷: <code>fire</code> 소형 (중앙값 <code>1.32%</code>, <code>&lt; 32² px²</code> <code>281</code>개), <code>smoke</code> 광범위 (중앙값 <code>40.0%</code>, <code>p95 = 92.7%</code>).</li>
      <li><strong>연속 프레임 누수 차단:</strong> 원본 Train/Val 간 근접 중복 <code>5,390</code>쌍 (<code>dHash &lt;= 3</code>, 동일 카메라 <code>98.7–99.7%</code>) 발견. 영상 그룹 + <code>SHA-256</code> + <code>dHash &lt;= 3</code>로 <code>3,735</code>개 독립 클러스터 구성 후 <strong><code>9,028</code> Train / <code>1,488</code> Val / <code>1,463</code> Frozen Test</strong> 분할 — <strong>누수 <code>0</code>건</strong> 검증.</li>
      <li><strong>실제 평가 영상 7개 (<code>Video_AI/a1_fire</code>):</strong> 공장 CCTV H.264 <code>1080p@24fps</code> 3개 (<code>factory1–3</code>, <code>31.1s</code>) + 세로 스마트폰 HEVC <code>1080×1920@30fps</code> 4개 (<code>phone1–4</code>, <code>283.1s</code>); 총 <strong><code>9,239</code>프레임 (<code>314.24s</code>)</strong>, GT 이벤트 <code>11</code>건 시각 검증.</li>
    </ul>
  </div>

  <div>
    <h2><span class="sec-num">2</span> 평가 프로토콜 및 모델 선정</h2>
    <ul>
      <li><strong>표준 측정 기준:</strong> <code>640×640</code>, <code>batch=1</code>, <code>conf=0.25</code>, <code>eval_iou=0.50</code>, <code>nms_iou=0.70</code>, <code>seed=42</code> 고정; COCO 101-pt <code>mAP50/50-95</code> (<code>conf &gt;= 0.001</code>, 1:1 GT 매칭). <strong>Frozen Test (<code>1,463</code>장)</strong>는 잠금 유지 후 <strong>단 1회</strong> 실행 (<code>--confirm-frozen-test</code>).</li>
    </ul>
    <table>
      <thead>
        <tr>
          <th>Exp 및 모델 (HF)</th>
          <th class="num">크기</th>
          <th class="num">P / R</th>
          <th class="num">F1</th>
          <th class="num">mAP50</th>
          <th class="num">E2E FPS</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><code>E01</code> YOLOv8n (<code>rabahdev</code>)</td>
          <td class="num">5.9 MB</td>
          <td class="num">0.41 / 0.44</td>
          <td class="num">0.4277</td>
          <td class="num">0.3181</td>
          <td class="num">42.53</td>
        </tr>
        <tr class="hl">
          <td><code>E02</code> YOLO11s (<code>leeyunjai</code>)</td>
          <td class="num">18.3 MB</td>
          <td class="num">0.43 / 0.56</td>
          <td class="num">0.4892</td>
          <td class="num">0.4319</td>
          <td class="num">38.95</td>
        </tr>
      </tbody>
    </table>
    <ul>
      <li><strong><code>E02</code> (<code>YOLO11s</code>) 선정 사유:</strong> 전 Val 지표 압도적 우위 (<code>+0.1138 mAP50</code>, <code>fire AP50 = 0.4158</code> vs <code>0.1463</code>), VRAM <code>130 MB</code> (<code>12 GB</code>의 <code>1.06%</code>), 실시간 <code>30 FPS</code> 상회. <em>(단일 클래스 모델 사전 제외).</em></li>
    </ul>
  </div>
</div>

<div class="fig-box">
  <img src="{fig1}" alt="그림 1: 정확도 개선 추이 및 하드웨어 성능" />
  <div class="fig-cap">
    <strong>그림 1:</strong> <em>(a)</em> <code>E01</code>(Val)에서 1회 최종 <strong>Frozen Test (<code>1,463</code>장, <code>1,511</code> GT)</strong>까지의 개선 추이: <code>E02</code> (<code>773 TP / 1,077 FP / 738 FN</code>, <code>F1=0.4600</code>) → <code>E03</code> (<code>1,244 / 236 / 267</code>, <code>F1=0.8318</code>) → <strong><code>E04</code> Val 고정 <code>0.40/0.35</code></strong> (<code>1,218 / 165 / 293</code>, <strong><code>P=0.8807, R=0.8061, F1=0.8417</code></strong>); Val→Test 편차 <code>-0.0076 mAP50</code>. <em>(b)</em> <code>scripts/run_benchmark.py</code> 실측 (<code>CUDA sync + pynvml</code>): <code>RTX 3060</code> <code>17.33 ms</code> 모델 / <code>25.67 ms</code> E2E (<code>36.7%</code> 사용률, <code>60°C</code>, <code>59.5 W</code>, <code>1.44 GB</code> RAM); 영상 7개 <code>35.03 FPS</code> (<code>162 MB</code> VRAM, <code>52.3 W</code>); <strong><code>i9-12세대 + RTX 3080 Ti</code> 추정</strong>은 CUDA 코어 <code>2.86×</code> (<code>10,240</code> vs <code>3,584</code>), 대역폭 <code>2.53×</code> (<code>912</code> vs <code>360 GB/s</code>), <code>batch=1</code> 실효 가속 <code>~1.9–2.3×</code> 및 CPU 디코딩 단축(<code>7.8→3.5–4.5 ms</code>) 근거 → <strong><code>~75–95 FPS</code> E2E</strong>.
  </div>
</div>

<h2><span class="sec-num">3</span> 오류 원인 분석 (<code>E02 → E03/E04</code>) 및 개선 전략 비교</h2>

<div class="fig-box">
  <img src="{fig2}" alt="그림 2: 원인별 FP 및 FN 감소 분석" />
  <div class="fig-cap">
    <strong>그림 2:</strong> Validation (<code>1,488</code>장, <code>1,551</code> GT) 오류 분해. <code>E02</code>는 연기 위치 이탈(<code>47%</code>)과 조명·배경 잡음이 주원인이며 FP의 <code>50.2%</code>가 <code>[0.25, 0.40)</code> 구간에 집중. <code>E03</code>은 인공 조명 FP <code>-96.5%</code>, 저대비 FP <code>-98.3%</code>, 배경 잡음 FP <code>-87.7%</code>를 감축하고 <code>E04</code>는 FP를 Val <code>180</code> / Test <code>165</code>로 추가 억제. 단, 소형 객체가 핵심 FN 병목으로 남음: Frozen Test에서 중형(<code>32²–96² px²</code>)은 <code>mAP50 2.8×</code> 향상(<code>0.164→0.467</code>)했으나 <strong>초소형 화염 <code>&lt; 32² px²</code>는 <code>640px</code>에서 <code>0/51</code> TP</strong> 기록.
  </div>
</div>

<table>
  <thead>
    <tr>
      <th style="width:23%">개선 기법</th>
      <th style="width:23%">비용 및 추론 지연</th>
      <th style="width:20%">소요 시간</th>
      <th style="width:34%">기대 효과 및 실측 성과</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong><code>E03</code> — 도메인 미세조정</strong> <em>(Fine-Tuning)</em></td>
      <td>로컬 GPU (<code>4.36 GB</code> VRAM), 라벨비 <code>0</code>, 추가 지연 <strong><code>0 ms</code></strong></td>
      <td><code>74.69분</code> (<code>30</code> ep, <code>batch=16</code>, <code>640px</code>, <code>AdamW</code>)</td>
      <td><strong>핵심(CCTV):</strong> Val <code>mAP50</code> <code>0.4319→0.8565</code>, Test <code>0.4036→0.8489</code>; Val FP <code>-78.3%</code> 및 FN <code>-63.9%</code> 감축.</td>
    </tr>
    <tr>
      <td><strong><code>E04</code> — 클래스별 임계값</strong> <em>(Val 전용)</em></td>
      <td><strong>~0</strong> (스칼라 후처리, 추가 지연 <strong><code>0 ms</code></strong>)</td>
      <td><code>&lt; 1분</code> (Val <code>289</code>쌍 탐색)</td>
      <td><strong>보완:</strong> <code>fire=0.40 / smoke=0.35</code> 고정, Val FP <code>-26.8%</code> 및 Test FP <code>-30.1%</code> 추가 감축 (<code>236→165</code>), Test <code>F1 = 0.8417</code>.</td>
    </tr>
    <tr class="hl">
      <td><strong><code>E05</code> — 인과적 시간 평활화</strong> <em>(Temporal)</em></td>
      <td><strong>~0</strong> (<code>k-of-n 5/10</code> + 히스테리시스 <code>0.20</code> + 쿨다운 <code>5s</code>)</td>
      <td><code>&lt; 1분</code> (<code>9,239</code>프레임 처리)</td>
      <td><strong>영상 스트림:</strong> Frame F1 <code>0.8173→0.8323</code>, 허위 구간 <code>-41.4% ~ -72.4%</code> 감축, <code>phone4</code> 화염 오탐 <code>100%</code> 제거.</td>
    </tr>
  </tbody>
</table>

<!-- ==================== PAGE 2 ==================== -->
<div class="page-break"></div>

<div class="p2-header">
  <span><strong>ORBRO-Fire-Smoke-Detection-A1</strong> — Task A1 기술 보고서 (2/2 페이지)</span>
  <span>실제 영상 7개 평가 · 오류 사례 시각화 · 한계 및 향후 로드맵</span>
</div>

<h2><span class="sec-num">4</span> 실제 영상 7개 평가 (<code>Video_AI/a1_fire</code>) 및 시간 평활화 (<code>E05</code>)</h2>

<table>
  <thead>
    <tr>
      <th>평가 구성 (<code>9,239</code>프레임, <code>11</code> GT 이벤트)</th>
      <th class="num">Frame P</th>
      <th class="num">Frame R</th>
      <th class="num">Frame F1</th>
      <th class="num">Neg FP (FPR)</th>
      <th class="num">허위 FP 구간</th>
      <th class="num">총 구간 수</th>
      <th class="num">탐지 지연</th>
      <th class="num">Any-Hazard F1</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>E02_baseline_single_frame</code> (<code>0.25 / 0.25</code>)</td>
      <td class="num">0.8844</td>
      <td class="num">0.7596</td>
      <td class="num">0.8173</td>
      <td class="num">875 (9.06%)</td>
      <td class="num">145</td>
      <td class="num">676</td>
      <td class="num">4.67s</td>
      <td class="num">0.8588</td>
    </tr>
    <tr>
      <td><code>E05_E02_consecutive_3</code> (엄격 필터)</td>
      <td class="num"><strong>0.8984</strong></td>
      <td class="num">0.6982</td>
      <td class="num">0.7857</td>
      <td class="num"><strong>696 (7.20%)</strong></td>
      <td class="num"><strong>40 (-72.4%)</strong></td>
      <td class="num"><strong>264 (-60.9%)</strong></td>
      <td class="num">5.43s</td>
      <td class="num">0.8228</td>
    </tr>
    <tr class="hl">
      <td><code>E05_E02_k_of_n_5_of_10</code> <em>(채택 구성)</em></td>
      <td class="num">0.8976</td>
      <td class="num"><strong>0.7759</strong></td>
      <td class="num"><strong>0.8323</strong></td>
      <td class="num">780 (8.07%)</td>
      <td class="num">85 (-41.4%)</td>
      <td class="num">466</td>
      <td class="num">5.43s</td>
      <td class="num"><strong>0.8708</strong></td>
    </tr>
    <tr>
      <td><code>E04_finetuned_single_frame</code> (<code>0.40 / 0.35</code>)</td>
      <td class="num">0.7166</td>
      <td class="num">0.0510</td>
      <td class="num">0.0953</td>
      <td class="num">178 (1.84%)</td>
      <td class="num">7</td>
      <td class="num">105</td>
      <td class="num">1.08s</td>
      <td class="num">0.1054</td>
    </tr>
  </tbody>
</table>

<div class="fig-box">
  <img src="{fig3}" alt="그림 3: 실제 영상 7개 구간 탐지 타임라인" />
  <div class="fig-cap">
    <strong>그림 3:</strong> 실제 영상 7개의 GT 대비 화염·연기 탐지 구간. <strong>주요 구간 (<code>E05 k_of_n_5_of_10</code>):</strong> <code>factory1</code> (<code>fire 4.29–8.04s</code>, <code>smoke 5.50–8.04s</code>, 정상 FP <code>0</code>), <code>factory2</code> (<code>smoke 2.96–8.04s</code>, <code>fire 4.42–8.04s</code>, 정상 FP <code>0</code>), <code>factory3</code> (<code>smoke 11.96–15.04s</code> — 초반 <code>0–1.2s</code> 연기 오탐 <code>12</code>프레임 완전 제거; <code>fire 4.54–15.04s</code>는 주황 안전조끼 오탐 <code>4.38–11.25s</code> 포함), <code>phone1–3</code> (<code>E05</code>는 <code>phone1</code> 화염 <code>97.5%</code> 추적, <code>E04</code>는 클립당 <code>0.4–1.2s</code>로 급락), <code>phone4</code> (<code>fire = None</code> — 화염 오탐 <code>8</code>개 구간 <code>9.34–13.54s</code> <strong>100%</strong> 제거, <code>smoke 0.17–26.60s</code> 유지).
  </div>
</div>

<h2><span class="sec-num">5</span> 오류 사례 및 개선 효과 시각화</h2>

<div class="fig-box">
  <img src="{fig4}" alt="그림 4: 실제 영상 프레임 오류 및 개선 검증" />
  <div class="fig-cap">
    <strong>그림 4:</strong> 실제 평가 영상 및 비교 데모 영상(<code>results/demo_videos/*_compare_E02_vs_E05.mp4</code>)에서 직접 추출한 프레임: <em>(a)</em> <code>factory3</code> 주황 반사 안전조끼 오탐 (<code>fire 0.56</code>, <code>E02</code>·<code>E04</code> 공통 발생); <em>(b)</em> &amp; <em>(c)</em> 인과적 시간 필터 <code>E05</code>가 <code>factory3</code> 초반 단일 프레임 연기 오탐과 <code>phone4</code> 연기·재 배경의 화염 오탐을 <code>100%</code> 즉시 차단(녹색 <code>FILTERED FP</code> 배지); <em>(d)</em> <code>phone1</code> OOD 치명적 망각 실증: <code>E02</code>는 근접 세로 화염을 탐지(<code>0.50</code>)하나 <code>E03/E04</code>는 완전 미탐(<code>FN</code>).
  </div>
</div>

<h2><span class="sec-num">6</span> 주요 한계 및 향후 개선 로드맵</h2>

<div class="lim-grid">
  <div class="lim-card">
    <div class="lt">1. OOD 도메인 이동 / 단일 도메인 학습 시 치명적 망각</div>
    <code>E03/E04</code>는 CCTV Frozen Test에서 <code>mAP50 = 0.8489</code>를 기록했으나 야외 세로 스마트폰 영상(<code>phone1–3</code>)에서 재현율 급락 (<code>Frame R = 0.0510</code>). <strong>해결방안:</strong> 다중 도메인 혼합 학습(D-Fire/근접 <code>30%</code> + CCTV <code>70%</code>), <code>lr0 &lt;= 0.001</code> 하향 또는 백본 초기 계층 동결.
  </div>
  <div class="lim-card amber">
    <div class="lt">2. 산업용 하드 부정 샘플 부족 (<code>0%</code> Negative Samples)</div>
    주황 안전조끼(<code>factory3</code>)와 노란 바닥 페인트(<code>phone3</code>, <code>0–28s</code>)에서 지속적 오탐 유발. <strong>해결방안:</strong> 주황/노란 PPE, 공장 고압 조명, 용접 불꽃, 태양 반사가 포함된 정상 배경 프레임 <code>10–20%</code> 구축.
  </div>
  <div class="lim-card blue">
    <div class="lt">3. 초소형 화염 해상도 한계 (<code>&lt; 32² px²</code>: <code>640px</code>에서 <code>0/51</code> TP)</div>
    원거리 초기 발화 영역이 <code>640px</code> 입력에서 <code>10.7 px</code> 미만으로 축소되어 화염 질감 손실. <strong>해결방안:</strong> <code>imgsz = 960</code> 고해상도 미세조정 또는 광각 감시 카메라 대상 타일 분할 추론(<code>SAHI</code>) 적용.
  </div>
  <div class="lim-card teal">
    <div class="lt">4. <code>_FL_</code> 연기 라벨 일관성 및 상용 배포 최적화</div>
    <code>_FL_</code> 화염 클립의 흑연기 미라벨링으로 화염 동반 시 연기 억제(<code>factory1</code>). <strong>해결방안:</strong> <code>_FL_</code> 연기 라벨 보강, 상업용 라이선스 명확한 기반 가중치 교체, <strong>TensorRT FP16 + NVDEC 디코딩</strong> 적용(현재 CPU 디코딩이 E2E 지연의 <code>~30–40%</code> 차지).
  </div>
</div>

<div class="footer-box">
  <strong>전체 동봉 산출물:</strong> 상세 기술 보고서 (<code>reports/A1_Report_VI.md</code>) · 재현 가이드 (<code>README.md</code>) · AI 활용 로그 및 회고 (<code>reports/AI_Usage_Log.md</code>, <code>reports/AI_Retrospective.md</code>) · 검증 출처 목록 (<code>reports/References.md</code>) · <code>E02</code> vs <code>E05</code> 비교 데모 영상 4개 (<code>results/demo_videos/*_compare_E02_vs_E05.mp4</code>) · 재현용 그래프/PDF 스크립트 (<code>scripts/build_2page_report_assets.py</code>, <code>scripts/render_2page_pdf.py</code>) · 단위 테스트 <code>37/37</code> 통과 (<code>pytest</code>).
</div>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Render visual 2-page A4 PDF report (vi, en, or ko).")
    parser.add_argument("--lang", choices=["vi", "en", "ko"], default="vi", help="Report language (vi, en, or ko).")
    args = parser.parse_args()

    if not CHROME_EXE.exists():
        raise FileNotFoundError(f"Chrome executable not found at {CHROME_EXE}")

    dir_map = {"vi": "figures_2page", "en": "figures_2page_en", "ko": "figures_2page_ko"}
    pdf_map = {
        "vi": "A1_Report_2Page_VI.pdf",
        "en": "A1_Report_2Page_EN.pdf",
        "ko": "A1_Report_2Page_KO.pdf",
    }
    title_map = {
        "vi": "Báo Cáo Kỹ Thuật Task A1 — ORBRO-Fire-Smoke-Detection-A1",
        "en": "Task A1 Technical Report — ORBRO-Fire-Smoke-Detection-A1",
        "ko": "Task A1 기술 보고서 — ORBRO-Fire-Smoke-Detection-A1",
    }

    fig_dir = ROOT / "reports" / dir_map[args.lang]
    pdf_out = ROOT / "reports" / pdf_map[args.lang]

    fig1 = _b64_img(fig_dir, "fig1_accuracy_and_benchmark.png")
    fig2 = _b64_img(fig_dir, "fig2_failure_reduction.png")
    fig3 = _b64_img(fig_dir, "fig3_video_timelines.png")
    fig4 = _b64_img(fig_dir, "fig4_visual_cases.png")

    body_fn = {"vi": build_body_vi, "en": build_body_en, "ko": build_body_ko}[args.lang]
    body = body_fn(fig1, fig2, fig3, fig4)

    extra_css = (
        '\n  body { font-family: "Malgun Gothic", "Noto Sans KR", "Segoe UI", Arial, sans-serif; font-size: 7.35pt; line-height: 1.31; }\n'
        if args.lang == "ko"
        else ""
    )

    html = f"""<!DOCTYPE html>
<html lang="{args.lang}">
<head>
<meta charset="utf-8" />
<title>{title_map[args.lang]}</title>
<style>{SHARED_CSS}{extra_css}</style>
</head>
<body>
{body}
</body>
</html>
"""

    with tempfile.TemporaryDirectory() as tmpdir:
        html_path = Path(tmpdir) / f"report_2page_{args.lang}.html"
        html_path.write_text(html, encoding="utf-8")

        cmd = [
            str(CHROME_EXE),
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_out}",
            html_path.as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not pdf_out.exists():
            raise RuntimeError(f"Chrome PDF export failed ({res.returncode}): {res.stderr}")

    pdf_bytes = pdf_out.read_bytes()
    pages = len(re.findall(rb"/Type\s*/Page\b", pdf_bytes))
    print(f"Exported {pdf_out} | size={len(pdf_bytes) / 1024:.1f} KB | pages={pages}")


if __name__ == "__main__":
    main()
