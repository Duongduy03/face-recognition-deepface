# Phase 4: Tinh chỉnh và đo trên webcam thật

> **Trạng thái (2026-12-06): làm được phần không cần webcam: ghi log trong trang, hiệu chỉnh ngưỡng bằng ảnh chưa train (phương án thay thế), bảng FPS có/không tracking trên video tổng hợp. CHƯA làm bước 3 và 4 (kịch bản S1 đến S10 trên webcam thật) nên chưa chốt giá trị mặc định (xem mục 7).** Thời lượng: **0,5 đến 1 ngày** (Ngày 1 là đủ nếu ít lỗi; Ngày 2 chỉ khi phải chỉnh lại nhiều).
> Cần xong: [Phase 3](PHASE_3_TRANG_STREAMLIT.md) (trang realtime chạy được trên webcam thật). Phase sau: [PHASE_5_TAI_LIEU.md](PHASE_5_TAI_LIEU.md). Tổng quan: [README.md](README.md).

## 1. Mục tiêu

Phase 2 đo trên khung giả (ảnh Pins dán lên nền), Phase 3 mới chỉ thử sơ. Phase này đo **trên webcam thật, nhiều người, nhiều điều kiện** và chỉnh tham số theo số liệu:

1. Chốt ngưỡng Unknown cho khung hình live (ngưỡng hiện tại hiệu chỉnh trên ảnh dataset, ảnh webcam khác về ánh sáng và góc).
2. Chốt tham số mặc định: kích thước mặt tối thiểu, độ rộng detect, tần suất embed, số phiếu.
3. Có bảng FPS và bảng lỗi đã biết, làm dữ liệu cho báo cáo (Phase 5).

## 2. Thời gian

| Ngày | Việc | Ước tính |
|---|---|---|
| Ngày 1 sáng | Bước 1 và 2: thêm ghi log vào trang, hiệu chỉnh lại ngưỡng Unknown trên ảnh qua pipeline realtime | 3 giờ |
| Ngày 1 chiều | Bước 3 và 4: người dùng thử theo kịch bản, Claude tổng hợp log và chỉnh tham số | 3 giờ |
| Ngày 2 (chỉ khi cần) | Bước 5 và 6: chỉnh lại, đo lại, điền kết quả, hỏi accept | 0,5 ngày |

## 3. Điều kiện đầu vào

- Phase 3 accept; người dùng đã thử webcam thật.
- Có ít nhất 2 người (hoặc ảnh người trên điện thoại) để thử đa người. Cần cả người **có trong dữ liệu** (một trong 105 người Pins hoặc thành viên đã chụp ảnh qua trang "📸 Chụp ảnh") và người **lạ**.

## 4. Các bước

### Bước 1. Ghi log từ trang realtime

Thêm tuỳ chọn "Ghi log phiên này" vào expander "Cài đặt nâng cao". Khi bật, mỗi 0,5 giây ghi một dòng vào `results/realtime/live_log_<giờ>.csv`:

`timestamp, scenario, track_id, name, confidence, box_w, box_h, display_fps, worker_fps, detect_ms, embed_ms, n_faces`

`scenario` là ô nhập chữ ngắn (ví dụ "2 người, sáng") để tách kịch bản khi phân tích. Ghi log nằm ở worker/processor, không ở luồng `recv`, và không làm chậm video.

### Bước 2. Hiệu chỉnh lại ngưỡng Unknown cho pipeline realtime

Vấn đề: `meta["threshold"]` được tính từ dự đoán out-of-fold trên crop RetinaFace của dataset (`train_model.calibrate_confidence_threshold`, `train_model.py`: phân vị 5% của độ tin cậy các mẫu đoán đúng). Crop từ detector realtime và ảnh webcam có phân bố khác, nên ngưỡng có thể quá chặt (nhiều người quen bị Unknown) hoặc quá lỏng.

Làm hai việc, **không ghi đè `meta` của model cũ**:

1. Script `calibrate_live_threshold.py` (mới): chạy ảnh `external/pins_demo_test/` qua đúng pipeline realtime (detector realtime, embed, classifier), tính phân bố độ tin cậy của các dự đoán **đúng** và của dự đoán **sai**, đề xuất ngưỡng (phân vị 5% của độ tin cậy đúng, giống quy ước hiện tại) cho từng thuật toán demo, in so với ngưỡng cũ. Ghi `results/realtime/live_threshold.csv`.
2. Trang realtime có thanh "Độ nhạy Unknown" cộng thêm một độ lệch vào ngưỡng của model (mặc định 0 = dùng nguyên `meta["threshold"]`). Nếu quyết định dùng ngưỡng mới, lưu vào `config.py` dưới dạng hằng riêng cho realtime (`RT_THRESHOLD_OFFSET = {"SVM-linear": ..., "KNN": ...}`), **không đụng ngưỡng của trang upload**.

Lưu ý khi giải thích kết quả: ngưỡng của mỗi thuật toán ở thang điểm riêng (KNN: âm của khoảng cách; SVM: `decision_function`; các thuật toán khác: xác suất), không so sánh giữa các thuật toán. DecisionTree, GaussianNB, LDA có xác suất bão hoà nên ngưỡng gần như vô dụng (xem `SATURATED_CONFIDENCE`, `app.py`).

### Bước 3. Kịch bản thử (người dùng làm, bật ghi log)

Mỗi kịch bản 60 giây, mỗi thuật toán demo (SVM-linear, KNN) một lượt. Ghi tên kịch bản vào ô `scenario`.

| # | Kịch bản | Điều cần quan sát |
|---|---|---|
| S1 | 1 người quen, nhìn thẳng, đủ sáng | Mốc chuẩn: đúng tên, thời gian lên nhãn |
| S2 | 1 người lạ, nhìn thẳng | Phải ra Unknown; ghi tỉ lệ bị nhận nhầm thành người quen |
| S3 | 2 người quen cùng khung | Hai khung, hai nhãn đúng, không đổi nhãn chéo |
| S4 | 3 người (một lạ) | Số mặt đúng, FPS worker, độ trễ |
| S5 | Người ra vào khung liên tục | Track mới có nhãn sau bao lâu; không còn khung ma |
| S6 | Mặt nghiêng 30 đến 45 độ, cúi, ngẩng | Nhãn đứng yên hay nhảy; Unknown tăng bao nhiêu |
| S7 | Thiếu sáng, ngược sáng (cửa sổ phía sau) | Có còn tìm thấy mặt không (detect_rate), đúng tên không |
| S8 | Đeo kính, đội mũ, đeo khẩu trang | Độ chính xác giảm bao nhiêu |
| S9 | Người ở xa (mặt nhỏ, gần ngưỡng `RT_MIN_FACE`) | Từ khoảng cách nào trở đi không nhận được |
| S10 | Ảnh người khác hiện trên điện thoại giơ lên | Ghi nhận đúng/sai (chỉ để nêu hạn chế: hệ thống **không** chống giả mạo) |

### Bước 4. Phân tích log và chỉnh tham số

Claude đọc các file log và tính cho từng kịch bản: tỉ lệ thời gian có nhãn đúng, tỉ lệ Unknown, thời gian lên nhãn đầu tiên, số lần đổi nhãn (nhấp nháy), `display_fps`, `worker_fps`. Vì log không có ground truth tự động, **người dùng ghi tên người thật** cho mỗi kịch bản (ô `scenario` hoặc bảng riêng) để so khớp.

Chỉnh theo bảng ưu tiên (mỗi lần chỉ đổi một tham số, đo lại):

| Triệu chứng | Tham số cần xem |
|---|---|
| Nhãn nhấp nháy giữa hai tên | Tăng `RT_VOTE_LEN`, `RT_MIN_VOTES`; kiểm tra ngưỡng Unknown |
| Lên nhãn chậm | Giảm `RT_EMBED_EVERY_S` cho track mới, tăng `RT_MAX_EMBEDS_PER_CYCLE` |
| FPS worker thấp khi nhiều mặt | Giảm `RT_DETECT_WIDTH`, tăng `RT_EMBED_EVERY_S`, xét tối ưu `scores` (Phase 2 mục 5.4) |
| Khung rung | Tăng `RT_BOX_SMOOTH` |
| Đổi nhãn chéo khi hai người đi ngang nhau | Giảm `RT_IOU_MATCH` hoặc thêm kiểm tra embedding khi ghép track |
| Người quen thường bị Unknown | Hạ ngưỡng (bước 2), kiểm tra ánh sáng và `RT_MIN_FACE` |
| Người lạ bị nhận nhầm | Tăng ngưỡng; nếu thuật toán bão hoà thì ghi vào hạn chế, đổi sang thuật toán khác |
| Mặt nhỏ không nhận được | Hạ `RT_MIN_FACE` hoặc tăng `RT_DETECT_WIDTH` (đánh đổi tốc độ) |

### Bước 5. Chốt giá trị mặc định

Ghi các giá trị cuối vào `config.py` (nhóm REALTIME) kèm chú thích lý do (một dòng, trỏ về file này).

### Bước 6. Đo FPS cuối cùng và kiểm tra lại trang upload

- Đo lại cho SVM-linear và KNN, với 1, 2, 3 mặt, **có tracking** (cấu hình cuối) và **không tracking** (`RT_EMBED_EVERY_S` rất nhỏ và `RT_MAX_EMBEDS_PER_CYCLE` lớn, để minh hoạ lợi ích của tracking). Điền bảng 7.1.
- `python check_upload_regression.py --compare` phải OK; upload tay một ảnh.

## 5. Tiêu chí hoàn thành

- [ ] Đã thử đủ kịch bản S1 đến S10 cho cả 2 thuật toán demo: **chưa, cần webcam và người thật**.
- [ ] Bảng 7.1 (FPS) đã điền (video tổng hợp); 7.2 (theo kịch bản) **chưa**; 7.3 (lỗi đã biết) mới có phần đo được.
- [ ] Ngưỡng Unknown realtime: có số liệu `live_threshold.csv` và đề xuất, **chưa quyết định** (giữ offset 0 cho đến khi thử webcam).
- [ ] Giá trị mặc định cuối đã ghi vào `config.py`: **chưa**, giữ mặc định Phase 2; đã thêm `RT_THRESHOLD_OFFSET`, `RT_THRESHOLD_SLIDER`.
- [x] Trang upload không đổi: `check_upload_regression.py --compare` OK, `AppTest` 3 trang không lỗi. Upload tay: chưa.

## 6. Rủi ro

| Rủi ro | Cách xử lý |
|---|---|
| Không đủ người có trong dữ liệu để thử | Dùng ảnh người trong `external/pins_demo_test/` hiện trên điện thoại (ghi rõ đây là ảnh, không phải mặt thật; chỉ dùng để đo, không dùng để kết luận về giả mạo) hoặc thêm vài người bằng trang "📸 Chụp ảnh" rồi train lại (tăng phạm vi, hỏi người dùng trước) |
| Số mẫu thử ít nên kết luận không chắc | Nêu rõ cỡ mẫu trong báo cáo, không dùng từ khẳng định |
| Ngưỡng mới tốt cho người quen nhưng làm người lạ lọt vào | Đo cả hai; ưu tiên không nhận nhầm người lạ nếu mục đích là điểm danh, và ghi quyết định |
| Chỉnh tham số theo một người thử nên không tổng quát | Thử ít nhất 2 người, ghi điều kiện ánh sáng |

## 7. Kết quả (điền sau khi làm)

### 7.1 FPS cuối cùng

**Đây là số đo trên video tổng hợp (ảnh `dataset/` dán lên nền, 25 khung/giây, 30 giây mỗi dòng, tham số mặc định), KHÔNG phải webcam thật** (xem mục 7.2). Chạy bằng `realtime_demo.py`; file `results/realtime/demo_p4_*.csv`. "Không tracking" = `embed_every_s=0.05` và `max_embeds_per_cycle=3` (embed mọi mặt ở mọi vòng).

| N mặt | Thuật toán | Tracking | display_fps | worker_fps | detect_ms | embed_ms | Thời gian lên nhãn (trung vị / p95) | Trễ kết quả (ms) |
|---|---|---|---|---|---|---|---|---|
| 1 | SVM-linear | có | 24,8 | 16,3 | 13,9 | 260 | 0,53 / 0,54 s | 47 |
| 1 | SVM-linear | không | 24,6 | 13,1 | 14,0 | 252 | 0,52 / 0,53 s | 125 |
| 2 | SVM-linear | có | 24,6 | 16,0 | 14,3 | 264 | 0,55 / 1,85 s | 47 |
| 3 | SVM-linear | có | 24,1 | 11,1 | 14,0 | 268 | 0,56 / 1,03 s | 94 |
| 3 | SVM-linear | **không** | 23,4 | **3,3** | 15,1 | 271 | **0,96** / 1,42 s | **578** |
| 1 | KNN | có | 25,0 | 18,9 | 13,6 | 162 | 0,36 / 0,36 s | 47 |
| 3 | KNN | có | 25,0 | 17,7 | 13,7 | 162 | 0,38 / 1,32 s | 47 |

Lợi ích của tracking thấy rõ ở 3 mặt: không tracking thì worker chỉ còn 3,3 vòng/giây (dưới chỉ tiêu 4), kết quả trễ 578 ms và nhãn đầu tiên chậm gần gấp đôi; có tracking thì 11,1 vòng/giây, trễ 94 ms. `display_fps` luôn 23 đến 25 vì luồng video không chờ worker. Các số này cùng mức với Phase 2 (mục 8 của [PHASE_2](PHASE_2_LOI_REALTIME.md)); khác nhau nhỏ giữa các lần chạy là do thời gian thật không lặp lại chính xác.

### 7.2 Kết quả theo kịch bản

**Chưa có.** Các kịch bản S1 đến S10 cần người thật trước webcam và bật "Ghi log phiên này" (phần mã đã xong: xem mục 7.5); mình không thử được. Bảng để trống cho đến khi bạn chạy và gửi các file `results/realtime/live_log_*.csv` cùng tên người thật của từng kịch bản.

| Kịch bản | Thuật toán | Đúng tên (% thời gian có nhãn) | Unknown (%) | Nhấp nháy/phút | Ghi chú |
|---|---|---|---|---|---|
| S1 đến S10 | SVM-linear, KNN | chưa thử | chưa thử | chưa thử | |

### 7.3 Lỗi đã biết

Chỉ gồm những gì đã đo (video tổng hợp và ảnh tĩnh chưa từng train); chưa có lỗi nào từ webcam thật.

| Tình huống | Hiện tượng | Nguyên nhân dự đoán | Có khắc phục được không |
|---|---|---|---|
| Ảnh tĩnh, YuNet | Bỏ sót 3,9% ảnh (43 trong 1.096 ảnh chưa train), trong khi RetinaFace tìm thấy hết (bản cache) | Detector nhỏ, nhanh kém RetinaFace với mặt nhỏ, nghiêng, bị che | Với video thì khung bị sót chỉ làm nhãn chậm vài trăm ms vì khung sau thử lại; chưa đo trên webcam |
| Người lạ | SVM-linear nhận nhầm người lạ thành người quen 9,7% (ngưỡng theo model) so với KNN 2,3% (299 ảnh người lạ) | Điểm tin cậy SVM-linear gần như không đổi nên ngưỡng kém phân biệt (Phase 0 và 2) | Một phần: nâng ngưỡng (mục 7.4), nhưng người quen cũng bị Unknown nhiều hơn; hoặc dùng KNN |
| Người quen bị Unknown (SVM-linear) | Ảnh tĩnh chưa train: 4,4% bị Unknown. Video tổng hợp: khoảng 20% số khung có nhãn là Unknown dù đúng người (KNN: 0 đến 5%) | Ngưỡng sát; trong video tổng hợp, mặt bị thu nhỏ trên nền xám nên crop xấu hơn (giả thuyết, chưa kiểm) | Chưa rõ mức trên webcam thật; chỉnh bằng thanh "Độ nhạy Unknown" |
| Người rời khung | Khung và nhãn còn hiện thêm tối đa `RT_MAX_AGE_S` = 1 giây | Thiết kế của tracker (giữ track qua các lần detect hụt) | Có: giảm `RT_MAX_AGE_S`, đổi lại khung dễ chớp khi detect hụt; chưa chỉnh |
| 3 mặt cùng lúc | Nhãn đổi 2 đến 4 lần mỗi phút, có 1 lần đổi id track trong 6 lần chạy mới | Ngưỡng Unknown làm nhãn nhảy giữa tên và Unknown | Giảm bằng ngưỡng ổn định hơn hoặc tăng `RT_VOTE_LEN`; chưa chỉnh vì cần webcam |
| Giả mạo (ảnh/video đưa lên camera) | Chưa thử; hệ thống không có chống giả mạo | Ngoài phạm vi (README mục 1) | Không trong phạm vi |
| Ánh sáng, góc nghiêng, kính, khẩu trang, mặt ở xa | Chưa thử | | |

### 7.4 Quyết định

**Ngưỡng Unknown** (từ `calibrate_live_threshold.py`; chi tiết ở mục 7.6). Đề xuất, **chưa áp dụng** (vì thiếu thử webcam thật):

| Thuật toán | Ngưỡng của model (`meta`) | Đề xuất (phân vị 5% độ tin cậy đúng, qua pipeline realtime) | Độ lệch đề xuất | Ảnh hưởng (ảnh tĩnh chưa train) |
|---|---|---|---|---|
| SVM-linear | 108,3294 | cao hơn khoảng 0,0002 | +0,0002 | người lạ lọt vào giảm 9,7% xuống 4,7%; người quen bị Unknown tăng 4,4% lên 6,1% |
| KNN | -0,9904 (khoảng cách 0,9904) | cao hơn khoảng 0,0076 | +0,0076 | người lạ lọt vào 2,3% xuống 2,0%; người quen bị Unknown 5,5% lên 5,9% |

Độ lệch của SVM-linear tính từ mô hình tạm huấn luyện trên 80% dữ liệu (ngưỡng 108,3291 theo 5-fold, 108,3293 theo realtime), nên +0,0002 gần như nằm trong sai số của phép đo: dùng làm hướng chỉ, không phải con số chính xác.

`config.RT_THRESHOLD_OFFSET` được thêm và để 0 cho cả hai thuật toán (nguyên ngưỡng của model); trang realtime có thanh "Độ nhạy Unknown" để thử. Muốn áp dụng đề xuất thì đặt `RT_THRESHOLD_OFFSET = {"SVM-linear": 0.0002, "KNN": 0.0076}`.

| Mục | Giá trị |
|---|---|
| Tham số mặc định cuối (bảng 5.1 của Phase 2) | **Giữ nguyên mặc định của Phase 2**: chưa có dữ liệu webcam để chỉnh. Số đo tổng hợp cho thấy mặc định đạt các chỉ tiêu tốc độ |
| Ngày làm, người accept | 2026-12-06, chưa accept (bước 3 và 4 chờ webcam thật) |

### 7.5 Ghi log từ trang realtime (bước 1)

Trong "Cài đặt nâng cao" có "Ghi log phiên này" và ô "Kịch bản". Khi bật, mỗi 0,5 giây ghi vào `results/realtime/live_log_<giờ>.csv` các cột `timestamp, scenario, track_id, name, confidence, box_w, box_h, display_fps, worker_fps, detect_ms, embed_ms, n_faces` và thêm cột `algo`; mỗi track một dòng, không có mặt nào thì một dòng trống. Ghi ở vòng số liệu của luồng script (không ở `recv`) nên không làm chậm video. Đã kiểm bằng gọi hàm ghi trực tiếp và dựng trang trong trình duyệt (thấy thanh và ô mới, không exception); chưa chạy với stream webcam thật. Tắt rồi bật lại ghi sang file mới. File log nằm trong `results/realtime/` và không bị git bỏ qua: xem lại trước khi commit nếu chứa thông tin cá nhân (tên người trong ô kịch bản).

### 7.6 Hiệu chỉnh ngưỡng bằng ảnh chưa từng train (bước 2)

`external/pins_demo_test/` không có, nên `calibrate_live_threshold.py` dùng **phương án thay thế**: chia 80/20 tập con 109 người (cùng cách chia như `benchmark.py`), train mô hình tạm trên 80% (không lưu, không ghi đè model), rồi đưa 20% còn lại (1.096 ảnh gốc, chưa từng train) qua đúng pipeline realtime (YuNet, mặt lớn nhất, ArcFace, classifier). "Người lạ": 300 người trong `dataset/` không thuộc tập con, mỗi người một ảnh (299 ảnh tìm thấy mặt). File: `results/realtime/live_threshold.csv`, `live_threshold_sweep.csv`.

| | SVM-linear | KNN |
|---|---|---|
| Độ chính xác trên mọi ảnh, đường RetinaFace (crop trong cache) | 0,990 | 0,984 |
| Độ chính xác trên mọi ảnh, đường realtime (ảnh không tìm thấy mặt tính là sai) | 0,945 | 0,944 |
| Độ chính xác trên ảnh YuNet tìm thấy mặt (96,1%) | 0,984 | 0,983 |
| Ngưỡng 5-fold của mô hình tạm / đề xuất realtime | 108,3291 / 108,3293 | -0,9983 / -0,9908 |
| Người lạ lọt vào ở ngưỡng model / đề xuất | 9,7% / 4,7% | 2,3% / 2,0% |

Bảng quét ngưỡng (người quen đúng được chấp nhận so với người lạ lọt vào, tại mỗi mức loại bỏ x% mẫu đúng) nằm trong `live_threshold_sweep.csv`: ví dụ loại 10% mẫu đúng thì người lạ lọt vào còn 1,3% (SVM-linear) và 0,7% (KNN). Ở mức loại 5% và 10%, KNN loại người lạ tốt hơn SVM-linear (2,0% so với 4,7%; 0,7% so với 1,3%); ở mức loại 20% thì SVM-linear nhỉnh hơn (0,3% so với 0,7%) nhưng khi đó cả hai đã loại một phần tư số người quen.

**Bù cho Phase 1 (độ chính xác khi đổi detector, trước đó chưa đo):** trên cùng ảnh chưa train, đổi sang YuNet làm độ chính xác trên mọi ảnh tụt **4,5 điểm (SVM-linear) và 3,9 điểm (KNN)**, vượt ngưỡng 3 điểm của Phase 1, và tỉ lệ tìm thấy mặt 96,1% dưới ngưỡng 97%. Gần như toàn bộ phần tụt đến từ ảnh bị sót mặt, không phải nhận sai: trên ảnh tìm thấy mặt, độ chính xác là 98,4% so với 99,0% (SVM-linear) và 98,3% so với 98,4% (KNN). Nên không có dấu hiệu cần train lại trên crop YuNet (nhánh 1B); xem [PHASE_1](PHASE_1_DETECTOR.md) mục 7. Đây là số trên ảnh tĩnh và trên mô hình tạm 80%, chưa phải video.

### 7.7 Hai phiên webcam thật (người dùng chạy sau khi có tính năng ghi log)

Hai file `results/realtime/live_log_20261206_174423.csv` (91 giây, SVM-linear rồi KNN) và `live_log_20261206_174636.csv` (50 giây, SVM-linear). **Không ghi tên kịch bản, không biết người trước camera là ai, một mặt mỗi lần**, nên không tính được độ chính xác và không thuộc kịch bản S1 đến S10 nào đã xác nhận. Chỉ số đọc được từ log (SVM-linear):

| | Phiên 1 | Phiên 2 |
|---|---|---|
| Hình trung vị (khung/giây) | 29,9 | 29,9 |
| Nhận diện trung vị / phân vị 10% (vòng/giây) | 20,9 / 14,5 | 23,8 / 17,0 |
| Detect trung vị (ms) | 16,8 | 16,6 |
| Embed + phân loại trung vị / phân vị 90% (ms) | 383 / 404 | 337 / 537 |
| Số track cho một người | 7 | 6 |
| Dòng có mặt: Unknown / chưa có nhãn / tên | 82 / 5 / 0 | 36 / 5 / 5 ("Alex Lawther", 1 track) |
| Dòng không thấy mặt | 23 | 53 |
| Điểm tin cậy nằm trong 0,001 dưới ngưỡng 108,3294 | 37/87 | 18/46 |

Nhận xét: tốc độ trên webcam thật đủ (hình 30 khung/giây); embed chậm hơn video tổng hợp (khoảng 340 đến 380 ms so với 260 ms), vì máy còn chạy trình duyệt và WebRTC. Nhiều track ngắn (0 đến 4 giây) cho một người cho thấy khung hay bị mất dấu rồi tạo lại; chưa điều tra nguyên nhân. Các track Unknown có điểm tin cậy sát dưới ngưỡng, đúng với đặc điểm của SVM-linear.

**Hai lỗi thật lộ ra từ các phiên này và từ việc người dùng tự thử trang upload** (chi tiết và cách sửa: [BAO_CAO_REALTIME.md](BAO_CAO_REALTIME.md) mục 9.2): đoạn KNN của phiên 1 toàn "Unknown" không có điểm tin cậy vì lỗi `'KNNClassifier' object has no attribute 'predict_proba'`; và trang upload với nguồn `.npz` báo `NameError: name 'source' is not defined`. Cả hai đã sửa; chưa có phiên webcam nào chạy lại KNN sau khi sửa.

## 8. Điểm dừng

Báo người dùng: bảng 7.1 đến 7.3, các giá trị mặc định đề xuất, hạn chế còn lại. Hỏi: **"Accept Phase 4 để sang Phase 5 (hoàn thiện tài liệu)?"** Cập nhật bảng trạng thái ở [README.md](README.md) mục 7.
