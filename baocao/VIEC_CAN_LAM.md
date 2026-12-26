# Việc cần làm tiếp với `Bao_cao_AI_moi.docx`

Số trang là số in ở chân trang, có thể lệch sau khi dán ảnh. Trong Word: ô **xanh lá** là chỗ chụp code, ô **vàng** là chỗ dán ảnh demo, chữ tô vàng **[ĐIỀN]** là chỗ điền kết quả. Khi dán ảnh, bấm vào ô rồi thay toàn bộ chữ trong ô bằng ảnh; giữ nguyên dòng chú thích bên dưới.

## 1. Chụp code (11 ảnh)

| Trang | Hình | Tệp | Dòng |
|---|---|---|---|
| 44 | Hình 3.4. Khai báo mười mô hình và thông số trong classifiers.py | `classifiers.py` | 74 đến 86 |
| 44 | Hình 3.5. Chia dữ liệu huấn luyện và kiểm thử trong benchmark.py | `benchmark.py` | 56 đến 70 |
| 46 | Hình 3.6. Mã nguồn tính các độ đo và ngưỡng Unknown | `benchmark.py` | 100 đến 115 |
| 75 | Hình 4.8. Hàm phát hiện khuôn mặt | `face_pipeline.py` | 45 đến 75 |
| 75 | Hình 4.9. Hàm trích đặc trưng khuôn mặt | `face_pipeline.py` | 87 đến 96 |
| 75 | Hình 4.10. Cài đặt KNN | `knn_func.py` | 13 đến 63 |
| 76 | Hình 4.11. Hàm lấy điểm tin cậy | `classifiers.py` | 111 đến 124 |
| 76 | Hình 4.12. Tính ngưỡng Unknown và huấn luyện mô hình | `train_model.py` | 56 đến 94 |
| 76 | Hình 4.13. Hàm nhận diện một khuôn mặt | `recognition.py` | 63 đến 76 |
| 76 | Hình 4.14. Nhận diện nhiều khuôn mặt trong một ảnh | `app.py` | 393 đến 435 |
| 77 | Hình 4.15. Theo dõi khuôn mặt trong video | `realtime.py` | 88 đến 136 |

## 2. Chụp ảnh demo (15 ảnh)

Mở ứng dụng bằng `streamlit run app.py`, rồi làm theo thứ tự:

- [ ] **Trang 43, Hình 3.2. Ví dụ ảnh trong bộ dữ liệu**
  - Cần chụp: mở thư mục `dataset/`, vào 2 đến 3 thư mục người (ví dụ `Adriana Lima`, `Tom Hardy`), để chế độ xem biểu tượng lớn rồi chụp màn hình.
  - Nên chọn người có ảnh đa dạng về góc mặt và ánh sáng.
- [ ] **Trang 47, Hình 3.7. Chạy chương trình so sánh mười mô hình**
  - Lệnh chạy: `python benchmark.py --quick` (bản rút gọn 20 người, ghi vào `output/benchmark_quick/`, không ghi đè kết quả báo cáo).
  - Cần chụp: phần cửa sổ có dòng “===== KNN =====”, “===== SVM-linear =====” kèm acc, f1, top3 và dòng “CV 5-fold”.
  - Khi trình bày cần nói rõ: đây là bản chạy thử 20 người, số liệu khác với bảng kết quả 109 người.
- [ ] **Trang 77, Hình 4.16. Khởi động ứng dụng**
  - Lệnh chạy: `streamlit run app.py`
  - Cần chụp: cửa sổ dòng lệnh có dòng “You can now view your Streamlit app” và địa chỉ `http://localhost:8501`.
- [ ] **Trang 78, Hình 4.17. Chụp ảnh và cắt khuôn mặt**
  - Thao tác: menu Chụp ảnh, nhập tên một thành viên, bấm Take Photo.
  - Cần chụp: ô tên, số ảnh hiện có, ảnh vừa chụp và dòng báo “Đã lưu ảnh”.
- [ ] **Trang 78, Hình 4.18. Khuôn mặt đã cắt được lưu theo tên người**
  - Cần chụp: thư mục `dataset/<Tên>/` trong File Explorer, chế độ biểu tượng lớn, thấy các khuôn mặt đã cắt ở nhiều góc.
- [ ] **Trang 78, Hình 4.19. Thêm người mới vào hai mô hình demo**
  - Thao tác: sau khi chụp đủ ảnh, bấm “Train người này”.
  - Cần chụp: khung xanh báo “train xong sau … giây … Model biết … người”.
- [ ] **Trang 79, Hình 4.20. Kết quả nhận diện của SVM tuyến tính**
  - Thao tác: menu Nhận diện, nguồn “Thuật toán phân loại (ArcFace)”, chọn “SVM-linear (demo)”, tải ảnh lên.
  - Ảnh dùng: `dataset/Christian Bale/Christian Bale149_576.jpg`
  - Cần chụp: cả thanh bên (thấy tên mô hình), ảnh kết quả có khung xanh và tên, bảng độ tin cậy, dòng ngưỡng Unknown.
- [ ] **Trang 79, Hình 4.21. Kết quả nhận diện của KNN trên cùng ảnh**
  - Thao tác: giữ nguyên ảnh vừa tải, đổi mô hình ở thanh bên sang “KNN (demo)”.
  - Cần chụp: như hình trước. Lưu ý bảng của KNN ghi “Khoảng cách” (nhỏ là giống), không phải “Độ tin cậy”.
- [ ] **Trang 79, Hình 4.22. Trường hợp hai mô hình cho kết quả khác nhau**
  - Ảnh dùng: `dataset/Christian Bale/Christian Bale173_594.jpg` (SVM tuyến tính nhận đúng, KNN trả về Unknown).
  - Cần chụp: hai ảnh kết quả của hai mô hình, đặt cạnh nhau.
- [ ] **Trang 80, Hình 4.23. Nhận diện ảnh có nhiều người**
  - Ảnh dùng: ảnh chụp chung từ hai người trở lên, trong đó có ít nhất một người đã huấn luyện và một người chưa.
  - Cần chụp: ảnh kết quả có cả khung xanh và khung đỏ, hai số “Nhận diện được” và “Không xác định”.
- [ ] **Trang 80, Hình 4.24. Nhận diện người lạ**
  - Ảnh dùng: `dataset/Adrian Nastase/1.jpg` (người này không có trong mô hình) hoặc ảnh một người ngoài nhóm.
  - Cần chụp: kết quả khung đỏ, tên “Unknown”.
- [ ] **Trang 80, Hình 4.25. Nhận diện qua webcam, một người**
  - Thao tác: menu Nhận diện realtime, chọn mô hình, bấm START, cho phép camera.
  - Cần chụp: video có khung và tên, kèm hàng chỉ số “FPS hiển thị”, “FPS nhận diện”, “Detect (ms)”, “Embed + phân loại (ms)”.
  - Ghi lại bốn chỉ số này cho cả SVM tuyến tính và KNN để điền vào Bảng 3.13.
- [ ] **Trang 81, Hình 4.26. Nhận diện qua webcam, nhiều người**
  - Cần chụp: hai khuôn mặt cùng lúc, mỗi người một khung và một tên; nên có một người lạ.
- [ ] **Trang 81, Hình 4.27. Trang so sánh mười mô hình**
  - Thao tác: menu So sánh mô hình, thẻ “10 thuật toán phân loại”.
  - Cần chụp: bảng sáu độ đo. Trang ghi hai mô hình đứng đầu theo F1 là SVM-linear và SVM-RBF; lý do demo KNN thay SVM RBF đã nêu ở mục 3.8.
- [ ] **Trang 83, Hình 4.28. Một số trường hợp nhận diện sai khi demo**
  - Cần chụp: 2 đến 4 ảnh màn hình các trường hợp hệ thống nhận sai hoặc trả về Unknown khi thử ở bảng trên, ghép thành một hình.
  - Ghi rõ điều kiện chụp dưới mỗi ảnh.

## 3. Điền chữ

- [ ] Các ô [ĐIỀN] ở trang 42, 56, 82, 83: dung lượng RAM máy A (Bảng 3.2), tốc độ webcam thật (Bảng 3.13), kết quả KT4 đến KT8 (Bảng 4.11), kết quả thử điều kiện khó (Bảng 4.12).
- [ ] Tên CPU của máy A ở Bảng 3.2: máy đo chỉ ghi được “Intel, Family 6 Model 191, 16 luồng”; nếu biết tên thương mại thì thay vào.
- [ ] Phiếu phân công nhiệm vụ: đã chia lại thành 11 tuần (04/10/2026 đến 20/12/2026) cho 3 thành viên. Đây là bản đề xuất, cả nhóm đọc lại và sửa dòng nào không đúng việc đã làm.
- [ ] Phiếu giao đề tài đã đổi tên, mục đích và yêu cầu; cần thầy xác nhận.
- [ ] Phiếu giao đề tài đang ghi “Hà nội, Ngày 20 Tháng 12 Năm 2026” trong khi ngày giao đề tài là 04/10/2026; kiểm tra lại ngày ký.

## 4. Sau khi dán xong

- [ ] Bấm Ctrl+A rồi F9, chọn “Update entire table” để cập nhật mục lục, danh mục hình và danh mục bảng.
