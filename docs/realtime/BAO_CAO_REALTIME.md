# Nhận diện khuôn mặt realtime bằng webcam

> **Trạng thái (2026-12-06, người dùng accept kết thúc dự án): đã cài đặt và đo xong phần không cần người trước webcam; phần thử webcam thật mới có 2 phiên ngắn (khoảng 140 giây, một mặt mỗi lần, không ghi tên kịch bản và không có đáp án).** Các kịch bản S1 đến S10 của kế hoạch chưa được thực hiện, nên chưa có độ chính xác trên webcam thật. Số liệu lấy từ `results/realtime/*.csv` và các bảng trong từng file phase; mục 12 ghi lệnh tạo lại từng nhóm số. Chưa commit.

## Tóm tắt

- **Làm được:** app có thêm trang "🎥 Nhận diện realtime": bật webcam của trình duyệt (`streamlit-webrtc`), tự phát hiện mặt, nhận diện **nhiều người cùng lúc** (mỗi người một khung và một nhãn tiếng Việt), người lạ ra "Unknown". Chỉ dùng nguồn "Thuật toán phân loại (ArcFace)" (SVM-linear, KNN và các thuật toán đã train). Trang upload ảnh và trang chụp ảnh giữ nguyên.
- **Nhanh:** detector YuNet mất khoảng 14 đến 17 ms mỗi khung 640x480, so với RetinaFace khoảng 1,5 giây (nhanh hơn khoảng 87 lần). Luồng video không chờ nhận diện: trên video tổng hợp hình chạy 23 đến 25 khung/giây, trên webcam thật khoảng 30 khung/giây; nhãn hiện sau 0,4 đến 0,6 giây (video tổng hợp).
- **Tracking có tác dụng:** với 3 mặt và SVM-linear, có tracking thì bộ nhận diện chạy 11,1 vòng/giây và kết quả trễ 94 ms; không tracking chỉ còn 3,3 vòng/giây, trễ 578 ms.
- **Độ chính xác (ảnh tĩnh chưa từng train, mô hình tạm 80%):** đổi từ RetinaFace sang YuNet làm độ chính xác trên mọi ảnh tụt 4,5 điểm (SVM-linear: 0,990 xuống 0,945) và 3,9 điểm (KNN: 0,984 xuống 0,944). Gần như toàn bộ do 3,9% ảnh bị sót mặt; trên ảnh YuNet tìm thấy mặt, độ chính xác 0,984 (SVM-linear) và 0,983 (KNN), gần bằng RetinaFace. Không cần train lại trên crop YuNet.
- **Hạn chế lớn nhất:** ngưỡng "Unknown" của SVM-linear rất sát (điểm tin cậy người quen và người lạ chỉ khác nhau vào khoảng 0,001 trên thang 108,33), nên người lạ lọt vào nhiều hơn KNN (9,7% so với 2,3% ở ngưỡng hiện tại) và người quen dễ bị Unknown. Trong 2 phiên webcam thật, hầu như mọi nhãn là Unknown và bộ theo dõi tạo nhiều track ngắn cho một người; chưa rõ người trước camera là ai nên chưa kết luận đúng hay sai.
- **Chưa đo / không làm:** kịch bản S1 đến S10 trên webcam; ánh sáng, góc nghiêng, kính, khẩu trang; chống giả mạo (ảnh hoặc video đưa lên camera); GPU; nguồn `.npz` và PostgreSQL cho realtime; truy cập từ máy khác (cần HTTPS).
- **Hai lỗi thật tìm ra khi chạy thử và đã sửa** (mục 9.2): KNN báo lỗi trong realtime ở phiên chạy lâu, và trang upload nguồn `.npz` báo `NameError`.

## 1. Yêu cầu

| Yêu cầu | Thực hiện |
|---|---|
| Mở webcam trong app, tự nhận diện khi có mặt | `streamlit-webrtc`, trang "🎥 Nhận diện realtime" (`realtime_page.py`) |
| Nhiều người trong một khung hình | Tracker theo IoU, mỗi mặt một track, một khung, một nhãn |
| Người lạ hiện "Unknown" | Ngưỡng Unknown của model, thêm thanh "Độ nhạy Unknown" |
| **Giữ nguyên chức năng upload ảnh tĩnh** | Chỉ chuyển 3 hàm nguyên văn sang `recognition.py`, `check_upload_regression.py --compare` (mục 10) |
| Chạy trên CPU | Có: không dùng GPU |

Ngoài phạm vi bản đầu: camera IP/RTSP, `cv2.VideoCapture` phía server, GPU, chống giả mạo, nguồn `.npz` và PostgreSQL.

## 2. Hiện trạng trước khi làm

| Phát hiện | Hệ quả |
|---|---|
| `detect_faces` dùng RetinaFace: 1,2 giây mỗi ảnh (đo lại ở máy Windows: trung vị 1.204 ms, p95 1.258 ms với ảnh 640x480) | Không chạy được từng khung: cần detector nhanh |
| `embed_face` (ArcFace) khoảng 127 ms mỗi mặt (đo lại), chỉ nhận một ảnh | Không embed mọi khung: dùng tracking, chỉ embed mặt mới hoặc đến hạn làm mới |
| SVM-linear: bước lấy điểm tin cậy (`scores`) làm tổng thời gian embed + phân loại chậm hơn KNN khoảng 80 đến 100 ms mỗi mặt (260 so với 162 ms) | Chấp nhận được nhờ tracking |
| Logic nhận diện lẫn trong `page_nhan_dien`; `draw_vietnamese_text` copy cả khung cho mỗi nhãn | Tách hàm thuần sang `recognition.py`; viết hàm vẽ riêng cho video |
| Model đã train trên toàn bộ 5.480 ảnh của 109 người, qua crop RetinaFace | Không đo độ chính xác bằng ảnh trong `dataset/`; đổi detector có thể làm lệch (mục 4) |

## 3. Thiết kế

```
Trình duyệt (webcam) ──WebRTC──► streamlit-webrtc
                                   │  mỗi frame: RealtimeProcessor.recv(frame)
                                   ├─► recognizer.submit(frame)             chỉ giữ frame mới nhất, bỏ frame cũ
                                   └─► draw_results(frame, recognizer.latest())   vẽ kết quả mới nhất, trả frame ngay

Worker thread (RealtimeRecognizer, realtime.py), lặp:
   frame mới nhất → thu nhỏ về detect_width → YuNet detect + align
                  → Tracker (IoU): khớp khung với track cũ, tạo track mới, làm mượt khung
                  → track thiếu phiếu / đến hạn làm mới (tối đa N mặt mỗi vòng)
                       → ArcFace embed → classifier → bỏ phiếu → nhãn
                  → công bố Snapshot bất biến cho luồng video vẽ
```

**Nguyên tắc: luồng video không bao giờ chờ nhận diện.** Hình luôn mượt; khung và nhãn đi sau hình vài chục đến vài trăm mili giây.

| File | Vai trò |
|---|---|
| `recognition.py` | Hàm thuần dùng chung (không import Streamlit): `draw_rounded_rectangle`, `predict_name_from_face`, `predict_name_with_algo` chuyển nguyên văn từ `app.py`; `FaceResult`, `make_algo_predictor`, `draw_results` mới |
| `realtime.py` | `iou`, `Track`, `Tracker`, `RealtimeRecognizer` (một worker, `submit`/`latest`/`update_params`/`stop`), `Snapshot`; `python -m realtime --selftest` |
| `realtime_page.py` | `RealtimeProcessor` (cho `streamlit-webrtc`) và giao diện trang: thanh chỉnh, số liệu, ghi log |
| `realtime_demo.py` | Chạy lõi offline trên video hoặc video tổng hợp có đáp án, in FPS, độ trễ, tỉ lệ nhận đúng |
| `app.py` | Thêm mục menu, khối sidebar riêng, hàm mỏng `page_realtime`; không sửa trang upload (ngoài việc sửa lỗi ở mục 9.2) |

- **Tracker:** ghép tham lam theo IoU giảm dần (ngưỡng 0,3); khung chưa ghép tạo track mới; track mất dấu quá 1 giây thì xoá; khung làm mượt bằng EMA. Một track cần embed lại khi chưa đủ phiếu, khi đổi diện tích khung quá 50%, khi đang là Unknown quá 0,5 giây, hoặc quá `embed_every_s`.
- **Bỏ phiếu:** giữ 5 kết quả gần nhất; nhãn hiện ra khi một tên có ít nhất 2 phiếu, trước đó khung xám và chữ "...".
- **Giới hạn embed:** mỗi vòng embed tối đa 1 mặt, ưu tiên mặt chưa có nhãn.
- **Một worker duy nhất,** nạp model trước khi mở WebRTC (`warm_up`) để việc nạp chậm không chặn kết nối. Worker tự dừng sau 30 giây không có frame (tránh thread mồ côi), và dừng khi `on_ended`.
- **Khác biệt có chủ ý với trang upload:** `draw_results` vẽ nhãn Unknown màu đỏ đúng như khung; trang upload giữ lỗi cũ (nhãn Unknown ra xanh dương) để không đổi hành vi.

## 4. Chọn detector

Đo trên máy Windows (CPU), khung 640x480 dựng từ ảnh `dataset/`, 30 lần mỗi loại khung (`results/realtime/detector_speed.csv`):

| Detector | 1 mặt: trung vị (p95) | 2 mặt | 3 mặt | Ghi chú |
|---|---|---|---|---|
| retinaface | 1.489 ms (1.613) | 1.541 | 1.541 | mốc |
| **yunet** | **17,1 ms (19,0)** | 17,2 | 14,4 | được chọn |
| centerface | 252 ms (261) | 259 | 286 | chậm gấp 4 đến 5 lần mục tiêu 60 ms |
| opencv, ssd, fastmtcnn | | | | không chạy được: OpenCV 5.0.0 không có `CascadeClassifier` và bỏ hỗ trợ Caffe; thiếu `facenet-pytorch` (không tự cài thêm) |

**Độ giống crop** (100 ảnh, cosine giữa embedding crop RetinaFace và crop detector khác, `crop_similarity.csv`): YuNet tìm thấy 96%, cosine trung vị 0,9245 (phân vị 5%: 0,8233); CenterFace 100%, 0,9244 (0,7898).

**Độ chính xác** (`calibrate_live_threshold.py`, mục 8; 1.096 ảnh chưa từng train, mô hình tạm 80%; thay cho `external/pins_demo_test/` vì thư mục đó không có):

| | SVM-linear | KNN |
|---|---|---|
| RetinaFace (crop trong cache), mọi ảnh | 0,990 | 0,984 |
| YuNet, mọi ảnh (sót mặt tính là sai), tìm thấy mặt 96,1% | 0,945 | 0,944 |
| YuNet, chỉ trên ảnh tìm thấy mặt | 0,984 | 0,983 |
| Chênh trên mọi ảnh | -4,5 điểm | -3,9 điểm |

**Quyết định (người dùng, 2026-12-06): dùng YuNet.** Theo bảng quyết định của kế hoạch (tụt không quá 3 điểm, tìm thấy mặt từ 97%), YuNet nominally không đạt, nhưng toàn bộ phần tụt đến từ 43 ảnh bị sót mặt chứ không phải nhận sai; với video, một khung bị sót chỉ làm nhãn chậm vài trăm ms. Quyết định chọn YuNet được đưa ra trước khi có số độ chính xác; số đo sau đó không cho thấy cần đổi.

## 5. Tham số

Mặc định (`config.py`, nhóm REALTIME; chưa chỉnh theo webcam thật, xem mục 7):

| Tham số | Giá trị | Ý nghĩa |
|---|---|---|
| `REALTIME_DETECTOR` | `yunet` | detector cho realtime (khác `DETECTOR_BACKEND`, là pipeline đã train model) |
| `RT_DETECT_WIDTH` | 640 | thu nhỏ khung về độ rộng này trước khi detect |
| `RT_MIN_FACE` | 60 | cạnh nhỏ nhất của khung mặt (px) |
| `RT_EMBED_EVERY_S` | 1,5 | làm mới nhãn một track sau ngần này giây |
| `RT_MAX_EMBEDS_PER_CYCLE` | 1 | số mặt tối đa được embed mỗi vòng |
| `RT_VOTE_LEN` / `RT_MIN_VOTES` | 5 / 2 | số kết quả bỏ phiếu / số phiếu tối thiểu để có nhãn |
| `RT_IOU_MATCH` | 0,3 | IoU để coi hai khung là một mặt |
| `RT_MAX_AGE_S` | 1,0 | track mất dấu quá ngần này giây thì xoá |
| `RT_BOX_SMOOTH` | 0,6 | hệ số làm mượt khung |
| `RT_THRESHOLD_OFFSET` | 0 cho cả hai thuật toán demo | độ lệch cộng vào ngưỡng Unknown, chỉ cho realtime |

Năm tham số đầu của hai nhóm (độ rộng detect, mặt nhỏ nhất, tần suất, số mặt mỗi vòng, số phiếu) và độ nhạy Unknown chỉnh được ngay trên trang, không khởi động lại stream.

## 6. Đo hiệu năng

**Video tổng hợp** (ảnh `dataset/` dán lên nền, phát 25 khung/giây, 30 giây mỗi dòng; `realtime_demo.py`, `demo_p4_*.csv`). Đây không phải webcam thật.

| N mặt | Thuật toán | Tracking | Hình (khung/giây) | Nhận diện (vòng/giây) | Detect (ms) | Embed + phân loại (ms) | Thời gian có nhãn, trung vị / p95 | Trễ kết quả |
|---|---|---|---|---|---|---|---|---|
| 1 | SVM-linear | có | 24,8 | 16,3 | 13,9 | 260 | 0,53 / 0,54 s | 47 ms |
| 1 | SVM-linear | không | 24,6 | 13,1 | 14,0 | 252 | 0,52 / 0,53 s | 125 ms |
| 2 | SVM-linear | có | 24,6 | 16,0 | 14,3 | 264 | 0,55 / 1,85 s | 47 ms |
| 3 | SVM-linear | có | 24,1 | 11,1 | 14,0 | 268 | 0,56 / 1,03 s | 94 ms |
| 3 | SVM-linear | không | 23,4 | 3,3 | 15,1 | 271 | 0,96 / 1,42 s | 578 ms |
| 1 | KNN | có | 25,0 | 18,9 | 13,6 | 162 | 0,36 / 0,36 s | 47 ms |
| 3 | KNN | có | 25,0 | 17,7 | 13,7 | 162 | 0,38 / 1,32 s | 47 ms |

"Không tracking" = `embed_every_s=0.05` và `max_embeds_per_cycle=3`. Chỉ tiêu của Phase 2: hình ≥ 20 khung/giây (đạt, 23,4 đến 25,0), nhận diện ≥ 4 vòng/giây với 3 mặt (đạt, 11,1 và 17,7), có nhãn ≤ 1,5 giây (đạt, 0,36 đến 0,56), nhãn đổi ≤ 2 lần mỗi phút mỗi track (đạt ở lần đo Phase 2: 0; lần đo Phase 4 có 2 đến 4 lần mỗi phút ở 3 mặt, xem mục 9.1). Trong 6 lần đo Phase 2, `label_accuracy` của KNN là 0,95 đến 1,00 và của SVM-linear là 0,81 đến 0,96; **ảnh lấy từ tập đã train nên số này lạc quan**, và với SVM-linear gần như toàn bộ nhãn sai là "Unknown".

**Webcam thật** (2 phiên, `live_log_20261206_174423.csv` và `live_log_20261206_174636.csv`, SVM-linear): hình trung vị 29,9 khung/giây; nhận diện trung vị 20,9 và 23,8 vòng/giây; detect trung vị 16,6 đến 16,8 ms; embed + phân loại trung vị 337 và 383 ms (chậm hơn video tổng hợp: máy còn chạy trình duyệt và WebRTC).

## 7. Kết quả theo kịch bản

**Chưa có.** Bảng S1 đến S10 của kế hoạch (người quen, người lạ, hai ba người, ra vào khung, nghiêng, thiếu sáng, kính mũ khẩu trang, ở xa, ảnh trên điện thoại) cần người trước webcam, ghi tên kịch bản và tên người thật. Mới có 2 phiên ngắn:

| Phiên | Thời lượng | Thuật toán | Số mặt (dòng log) | Số track | Nhãn |
|---|---|---|---|---|---|
| `live_log_20261206_174423` | 91 s | SVM-linear 110 dòng, KNN 18 dòng | 0: 24; 1: 100; 2: 4 | 7 (SVM-linear) | SVM-linear: 82 Unknown và 5 chưa có nhãn trên 87 dòng có mặt; KNN: toàn Unknown không có điểm tin cậy (lỗi, mục 9.2) |
| `live_log_20261206_174636` | 50 s | SVM-linear | 0: 53; 1: 46 | 6 | 36 Unknown, 5 chưa có nhãn, 5 dòng "Alex Lawther" (1 track, 2,5 giây) trên 46 dòng có mặt |

Cả hai phiên không ghi tên kịch bản và không biết người trước camera là ai, nên **không tính được độ chính xác**. Nếu người đó không nằm trong 109 người thì "Unknown" là đúng và "Alex Lawther" là nhận nhầm; nếu có ảnh người khác giơ lên thì khác. Điều quan sát được độc lập với đáp án: điểm tin cậy SVM-linear của các track Unknown nằm sát dưới ngưỡng (108,3294): 37/87 và 18/46 dòng nằm trong 0,001 dưới ngưỡng; và có 6 đến 7 track trong 50 đến 90 giây cho một người ở trước camera, nhiều track chỉ sống 0 đến 4 giây (khung bị mất dấu rồi được tạo lại).

## 8. Ngưỡng Unknown

Ngưỡng trong model được tính bằng dự đoán out-of-fold trên crop RetinaFace (phân vị 5% độ tin cậy của mẫu đoán đúng): SVM-linear 108,3294, KNN -0,9904 (khoảng cách 0,9904). `calibrate_live_threshold.py` đưa ảnh chưa từng train qua đúng pipeline realtime (mô hình tạm 80%, 1.096 ảnh người quen, 299 ảnh người lạ lấy từ những người ngoài tập con) để đo lại (`live_threshold.csv`, `live_threshold_sweep.csv`):

| | SVM-linear | KNN |
|---|---|---|
| Ngưỡng 5-fold của mô hình tạm / đề xuất cho realtime | 108,3291 / 108,3293 | -0,9983 / -0,9908 |
| Người quen bị Unknown: ngưỡng model / đề xuất | 4,4% / 6,1% | 5,5% / 5,9% |
| **Người lạ lọt vào:** ngưỡng model / đề xuất | **9,7% / 4,7%** | **2,3% / 2,0%** |

Loại thêm 10% mẫu đúng thì người lạ lọt vào còn 1,3% (SVM-linear) và 0,7% (KNN). Ngưỡng của từng thuật toán ở thang riêng, không so với nhau. **Đề xuất, chưa áp dụng:** `RT_THRESHOLD_OFFSET = {"SVM-linear": 0.0002, "KNN": 0.0076}`. Độ lệch của SVM-linear nằm gần sai số phép đo (mô hình tạm huấn luyện trên 80% dữ liệu). Với SVM-linear, điểm của người quen và người lạ cách nhau chỉ khoảng 0,001 trên thang 108, nên khó chọn ngưỡng ổn định; với mục đích điểm danh (ưu tiên không nhận nhầm người lạ) KNN là lựa chọn an toàn hơn.

## 9. Các trường hợp sai và hạn chế

### 9.1 Hạn chế đã thấy trong số đo

| Tình huống | Hiện tượng | Nguyên nhân dự đoán |
|---|---|---|
| Ảnh tĩnh, YuNet | Bỏ sót 3,9% ảnh (43/1.096) | Detector nhỏ kém RetinaFace với mặt nhỏ, nghiêng, bị che |
| Người lạ, SVM-linear | Nhận nhầm thành người quen 9,7% ở ngưỡng model (KNN 2,3%) | Điểm tin cậy gần như không đổi |
| Người quen bị Unknown | Ảnh tĩnh 4,4% (SVM-linear); video tổng hợp khoảng 20% số khung có nhãn | Ngưỡng sát; trong video tổng hợp mặt bị thu nhỏ trên nền xám (giả thuyết, chưa kiểm) |
| Người rời khung | Khung còn hiện thêm tối đa 1 giây | `RT_MAX_AGE_S` |
| 3 mặt cùng lúc | Nhãn đổi 2 đến 4 lần mỗi phút trong Phase 4 (0 ở Phase 2); 1 lần đổi id track | Ngưỡng làm nhãn nhảy giữa tên và Unknown |
| Webcam thật | Nhiều track ngắn cho một người | Chưa rõ: mất dấu khi detect hụt hoặc mặt di chuyển nhanh hơn mức IoU 0,3 giữa hai lần xử lý; chưa điều tra |

Hạn chế chung: **không chống giả mạo** (ảnh hoặc video đưa lên camera sẽ bị nhận diện như người thật; chưa thử); chỉ nguồn "Thuật toán phân loại" (không có `.npz`, PostgreSQL); chỉ CPU; webcam chỉ chạy trên `localhost` hoặc HTTPS (mở từ máy khác qua `http://<ip>:8501` bị trình duyệt chặn); một tab realtime mỗi lúc là hợp lý (mỗi stream một bộ nhận diện); Random Forest và Extra Trees quá nặng cho realtime (trang cảnh báo); Decision Tree, Gaussian NB, LDA bão hoà nên ngưỡng Unknown vô dụng; cỡ mẫu thử nhỏ, các số trên ảnh tĩnh dùng mô hình tạm 80% nên chỉ gần đúng với model đầy đủ.

### 9.2 Hai lỗi thật tìm ra khi chạy thử

Cả hai được phát hiện nhờ người dùng chạy app thật (đọc cửa sổ chạy `streamlit`), không phải nhờ các kiểm tra tự động trước đó.

1. **KNN trong realtime báo `'KNNClassifier' object has no attribute 'predict_proba'`,** nên mọi mặt thành "Unknown" với độ tin cậy trống (log phiên 1, đoạn KNN). Nguyên nhân: `classifiers.scores` kiểm tra loại mô hình bằng `isinstance(model, KNNClassifier)`; ở phiên chạy lâu mà code được sửa khi app đang chạy, module `classifiers` nhiều khả năng bị nạp lại nên model đang nằm trong `st.cache_resource` thuộc lớp cũ, `isinstance` sai và rơi vào `predict_proba`. Mình chưa tái hiện được bên trong Streamlit; chỉ tái hiện được cơ chế (nạp lại module rồi gọi `scores` với model cũ cho đúng lỗi này). Đã sửa: `scores` nhận KNN bằng giao diện (`.scores`), không bằng `isinstance`. Thêm: nếu bộ phân loại báo lỗi (độ tin cậy `None`) thì không bỏ phiếu "Unknown" giả, và trang hiện cảnh báo sau 3 lỗi liên tiếp.
2. **Trang upload với nguồn `.npz` báo `NameError: name 'source' is not defined`** khi tải ảnh lên. Đây là sót của chính mình khi khôi phục `main()` ở Phase 0: hàm `_recognize_upload` dùng `source` mà không được truyền vào ở nhánh KNN theo embedding. Các lần kiểm bằng `AppTest` trước đó chỉ dựng trang, không tải ảnh nên không thấy. Đã sửa (truyền `source`); và `check_upload_regression.py` giờ chạy thật cả hai nhánh của trang upload (nguồn thuật toán và nguồn `.npz`) để bắt lỗi dạng này.

## 10. Hồi quy trang upload

`check_upload_regression.py` mô phỏng đường đi của trang upload bằng hàm thật (không cần trình duyệt): `detect_faces` rồi `predict_name_with_algo` cho từng mặt, với SVM-linear và KNN, trên 3 ảnh một mặt và 1 ảnh ghép 2 mặt; so khung và tên (phải giống hệt), độ tin cậy (lệch không quá 1e-5) và băm SHA1 của ảnh vẽ bằng hàm vẽ của trang upload. Bản tham chiếu `upload_golden.json` được ghi **trước khi** sửa `app.py`. Kết quả cuối: **OK** (8 cặp ảnh x thuật toán giống bản tham chiếu, băm vẽ giống, các nhánh trang upload chạy không lỗi). Lưu ý: ảnh tham chiếu lấy từ `dataset/` (ảnh đã train) vì `external/pins_demo_test/` không có; đủ để chứng minh "trước và sau giống nhau", không dùng để đo độ chính xác. **Chưa làm:** upload tay một ảnh qua trình duyệt (người dùng đã gặp lỗi ở mục 9.2 khi tự thử nguồn `.npz`; nguồn thuật toán chưa được người dùng xác nhận lại sau khi sửa).

## 11. Cách dùng

1. Cài thư viện và train model (lần đầu): `pip install -r requirements.txt`, `python train_model.py`.
2. `streamlit run app.py`, mở `http://localhost:8501` (camera chỉ chạy trên `localhost` hoặc HTTPS).
3. Chọn "🎥 Nhận diện realtime", chọn thuật toán ở thanh bên (SVM-linear hoặc KNN), bấm START, cho phép camera. Nhãn hiện sau khoảng 1 giây.
4. "Cài đặt nâng cao": độ nhạy Unknown, ghi log phiên (file `results/realtime/live_log_<giờ>.csv`), ô tên kịch bản, và các thanh tham số. Checkbox "Chế độ gỡ lỗi" ở thanh bên hiện số thread.

## 12. Tái lập

```bash
pip install -r requirements.txt                    # gồm streamlit-webrtc, av
python train_model.py                               # SVM-linear + KNN trên ArcFace, không detect
python -m realtime --selftest                       # tracker, không cần model
python benchmark_realtime_detector.py --skip-accuracy --detectors yunet centerface retinaface   # detector_speed.csv, crop_similarity.csv, crops_compare.jpg
python calibrate_live_threshold.py                  # live_threshold.csv, live_threshold_sweep.csv (mô hình tạm 80%, vài phút lần đầu vì phải detect và embed 1.400 ảnh)
python realtime_demo.py --images dataset --faces 3 --seconds 30 --algo SVM-linear --name thu
python realtime_demo.py --images dataset --faces 3 --seconds 30 --algo SVM-linear --param embed_every_s=0.05 max_embeds_per_cycle=3 --name thu_notrack
python check_upload_regression.py --save            # chỉ khi chấp nhận thay đổi cố ý của trang upload
python check_upload_regression.py --compare         # phải ra OK sau mỗi lần sửa app.py, recognition.py, detect_faces
```

Trên Windows dùng `.venv\Scripts\python.exe`. Khi có `external/pins_demo_test/`, phần B (độ chính xác) của `benchmark_realtime_detector.py` tự chạy (`--per-person 3`), và `realtime_demo.py --images external/pins_demo_test` cho `label_accuracy` không còn lạc quan. Các lệnh `realtime_demo.py` mặc định đọc ảnh từ `dataset/` (đã train) nên `label_accuracy` lạc quan. Những lệnh trên đã được chạy trong quá trình làm; bước dựng lại chung một lượt từ đầu chưa được chạy lại thành chuỗi.

## 13. File liên quan

- **Mới:** `recognition.py`, `realtime.py`, `realtime_page.py`, `realtime_demo.py`, `check_upload_regression.py`, `benchmark_realtime_detector.py`, `calibrate_live_threshold.py`, `docs/realtime/*.md`, `results/realtime/*` (CSV, `upload_golden.json`, `crops_compare.jpg`, `demo_3faces.mp4`, hai file `live_log_*.csv`).
- **Sửa:** `app.py` (mục menu, `page_realtime`, `HEAVY_ALGOS`, import lại 3 hàm, khôi phục `main()` và sửa `source`), `face_pipeline.py` (`detect_faces(..., backend=None)`), `config.py` (`REALTIME_DETECTOR`, nhóm `RT_*`), `classifiers.py` (`scores` nhận KNN bằng giao diện), `requirements.txt` (`streamlit-webrtc`, `av`), `.gitignore` (`.venv-linux/`), `.claude/launch.json` (cấu hình cổng 8502), `README.md`, `CLAUDE.md`, `docs/SO_SANH_THUAT_TOAN.md`.
- **Dữ liệu cá nhân:** hai file `live_log_*.csv` chứa tên được nhận diện và kích thước khung; xem lại trước khi commit.
- Kế hoạch và số liệu từng giai đoạn: [README.md](README.md), `PHASE_0` đến `PHASE_5`.
