import hashlib
import os
import json
import time
import uuid

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from PIL import ImageFont, ImageDraw, Image
from config import (
    ALGO_RESULTS_DIR, BENCH_EMBEDDING, DATASET_DIR, DEMO_ALGORITHMS, RESULTS_DIR, MODEL_NAMES, DETECTOR_BACKEND,
    PIPELINE_FINGERPRINT, REALTIME_DETECTOR, model_path, normalize_name,
)
import classifiers
import train_model
import train_person
import ui
import vector_db
from face_pipeline import detect_faces, embed_face, ensure_face_cache
from knn_func import load_knn_from_npz
from recognition import draw_rounded_rectangle, predict_name_from_face, predict_name_with_algo

TARGET_IMAGES_PER_PERSON = 10
SOURCE_NPZ = "File .npz"
SOURCE_PG = "PostgreSQL (pgvector)"
SOURCE_ALGO = f"Thuật toán phân loại ({BENCH_EMBEDDING})"
HEAVY_ALGOS = {"RandomForest", "ExtraTrees"}   # file model ~0,8 / ~1,6 GB: nạp chậm, không hợp realtime
SATURATED_CONFIDENCE = {"DecisionTree", "GaussianNB", "LDA"}   # độ tin cậy bão hòa: ngưỡng Unknown vô hiệu (xem báo cáo mục 7.1)

# =========================
# CẤU HÌNH GIAO DIỆN
# =========================
st.set_page_config(
    page_title="AI HAUI - Face Recognition with DeepFace",
    layout="wide",
    page_icon=":material/face:",
)
ui.inject_css()


# =========================
# LOAD MODEL KNN
# =========================
@st.cache_data(ttl=30)
def pg_models():
    """Các mô hình đã nạp vào PostgreSQL (rỗng nếu DB không chạy)."""
    return vector_db.available_models()


def available_models(source=SOURCE_NPZ):
    """Các mô hình đã được train: có file output/model_knn_<tên>.npz, hoặc đã nạp vào PostgreSQL."""
    if source == SOURCE_PG:
        in_db = pg_models()
        return [m for m in MODEL_NAMES if m in in_db]
    return [m for m in MODEL_NAMES if os.path.exists(model_path(m))]


@st.cache_resource
def load_model(model_name, mtime):
    # mtime nằm trong khóa cache: train lại thì file đổi và model được nạp lại
    return load_knn_from_npz(model_path(model_name))


@st.cache_resource
def pg_connection():
    return vector_db.connect()


def get_pg_conn():
    conn = pg_connection()
    if conn.closed or conn.broken:   # DB khởi động lại: mở kết nối mới
        pg_connection.clear()
        conn = pg_connection()
    return conn


def get_knn(model_name, source=SOURCE_NPZ):
    if source == SOURCE_PG:
        return vector_db.load_pg_knn(model_name, get_pg_conn())
    return load_model(model_name, os.path.getmtime(model_path(model_name)))


def algo_trained(algo):
    """Đã train bằng `python train_model.py [--algo ...]`: có file output/model_<embedding>_<thuật toán>.*"""
    return os.path.exists(classifiers.model_file(algo, BENCH_EMBEDDING))


def algo_models():
    """Các thuật toán đã train, theo thứ tự hiển thị."""
    return [a for a in classifiers.display_order() if algo_trained(a)]


def algo_label(algo):
    """Nhãn trong ô chọn: 2 thuật toán demo có ⭐ (và nằm đầu danh sách, xem classifiers.display_order); chưa train thì ghi rõ."""
    label = f"⭐ {algo} (demo)" if algo in DEMO_ALGORITHMS else algo
    return label if algo_trained(algo) else f"{label} (chưa train)"


# Random Forest (~0,8 GB) và Extra Trees (~1,6 GB) rất nặng: chỉ giữ tối đa 3 mô hình trong RAM, mô hình ít dùng nhất bị bỏ
@st.cache_resource(max_entries=3)
def load_algo(algo, mtime):
    # mtime nằm trong khóa cache: train lại thì file đổi và mô hình được nạp lại. File .joblib là pickle, chỉ nạp file tự train
    return classifiers.load(classifiers.model_file(algo, BENCH_EMBEDDING))


def get_algo(algo):
    return load_algo(algo, os.path.getmtime(classifiers.model_file(algo, BENCH_EMBEDDING)))


# =========================
# HÀM TIỆN ÍCH
# =========================
def _save_image(frame, person_folder_path: str):
    """Lưu ảnh BGR vào dataset (hỗ trợ Unicode path)"""
    if not os.path.exists(person_folder_path):
        os.makedirs(person_folder_path, exist_ok=True)

    try:
        is_success, img_encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not is_success:
            return False, "Lỗi mã hóa ảnh"

        # tên file không dựa vào số ảnh đang có: image_key (<Tên>/<file>) là khóa chung trong DB của nhóm,
        # hai máy cùng đặt "1.jpg" sẽ ghi đè ảnh của nhau
        file_name = f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.jpg"
        file_path = os.path.join(person_folder_path, file_name)

        with open(file_path, "wb") as f:
            f.write(img_encoded.tobytes())

        return True, file_path
    except Exception as e:
        return False, str(e)


def _load_font(font_size):
    # arial.ttf có sẵn trên Windows; các hệ khác thử DejaVu rồi font mặc định của PIL
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, font_size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_vietnamese_text(img_bgr, text, pos, font_size=24, color=(0, 255, 0)):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb)
    draw = ImageDraw.Draw(img_pil)

    draw.text(pos, text, font=_load_font(font_size), fill=color)

    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


# =========================
# PAGE 1: CHỤP ẢNH
# =========================
def page_chup_anh():
    ui.page_header(
        "Thu thập dữ liệu",
        "Chụp ảnh khuôn mặt qua webcam, huấn luyện nhanh cho người mới và đồng bộ lên cơ sở dữ liệu.",
        meta=[("Detector", DETECTOR_BACKEND), ("Mục tiêu", f"{TARGET_IMAGES_PER_PERSON} ảnh / người")],
    )

    col_info, col_cam = st.columns([5, 7], gap="large")
    with col_info:
        with ui.card("Thông tin người dùng", "Tên người sẽ được dùng làm tên thư mục trong dataset.", step=1):
            person_name = normalize_name(st.text_input(
                "Tên hoặc mã định danh (có thể có dấu, ví dụ: Mạnh, Khang, Nguyễn Văn A)",
                "",
            ))

            if person_name.strip():
                person_folder_path = os.path.join(DATASET_DIR, person_name.strip())
                current_count = 0
                if os.path.exists(person_folder_path):
                    current_count = len(
                        [
                            f
                            for f in os.listdir(person_folder_path)
                            if os.path.isfile(os.path.join(person_folder_path, f))
                        ]
                    )
                st.caption(f"Hiện có {current_count}/{TARGET_IMAGES_PER_PERSON} ảnh của `{person_name}` trong dataset.")
                st.progress(min(current_count / TARGET_IMAGES_PER_PERSON, 1.0))
            else:
                st.warning("Hãy nhập tên trước khi chụp ảnh.")

    with col_cam:
        with ui.card("Chụp ảnh khuôn mặt", "Chụp gần, đủ sáng; hệ thống tự cắt và lưu khuôn mặt lớn nhất trong khung hình.", step=2, emphasis=True):
            picture = st.camera_input("Chụp ảnh khuôn mặt", key="camera_capture", label_visibility="collapsed")

            if picture is not None:
                _process_capture(picture.getvalue(), person_name)

    col_train, col_sync = st.columns(2, gap="large")
    with col_train:
        _train_section(person_name.strip())
    with col_sync:
        _sync_section()


@st.fragment(run_every=3)      # tự cập nhật tiến độ, không chạy lại cả trang (camera giữ nguyên)
def _train_section(person_name):
    """Nút train người vừa chụp. Việc train chạy ở tiến trình riêng (train_person.py) nên không đóng băng app."""
    with ui.card(
        "Train người này",
        "Có 1 ảnh là bấm được, càng nhiều ảnh nhận càng đúng. Khoảng 1 phút sau là nhận diện được, "
        "rồi ngưỡng Unknown được tính lại ở nền thêm vài phút.",
        step=3,
    ):
        status = train_person.read_status()
        busy = bool(status) and status["state"] in train_person.RUNNING
        count = len(train_person.photos(person_name))
        if person_name:
            st.caption(f"`{person_name}`: {count} ảnh trong dataset "
                       f"(cần ít nhất {train_person.MIN_PHOTOS}). Kiểm tra đúng tên: gõ sai sẽ thành một người mới.")
        if st.button("Train người này", type="primary", icon=":material/model_training:",
                     disabled=busy or count < train_person.MIN_PHOTOS):
            train_person.start(person_name)
            st.rerun(scope="fragment")
        st.caption(f"Chỉ train {' và '.join(DEMO_ALGORITHMS)}; các thuật toán khác không biết người mới.")

        if not status:
            return
        who = status.get("person", "")
        if status["state"] in ("preparing", "training"):
            st.info(f"**{who}**: {status['message']} (đã {time.time() - status['started']:.0f} giây)",
                    icon=":material/hourglass_top:")
        elif status["state"] == "calibrating":
            st.success(f"**{who}**: dùng được ngay (sau {status.get('ready_s', '?')} giây). Đang tính lại ngưỡng Unknown ở nền, "
                       "app sẽ hơi chậm. Trang realtime: bấm STOP rồi START lại để nạp model mới.", icon=":material/check_circle:")
        elif status["state"] == "done":
            st.success(f"**{who}**: train xong sau {status.get('total_s', '?')} giây, đã gồm ngưỡng mới. "
                       f"Model biết {status.get('n_people', '?')} người.", icon=":material/check_circle:")
        else:
            st.error(f"**{who}**: train thất bại. {status.get('message', '')}", icon=":material/error:")


def _process_capture(bytes_data, person_name):
    if not person_name.strip():
        st.error("Bạn chưa nhập tên/mã định danh.")
        return

    # Streamlit chạy lại cả trang mỗi khi bấm nút (kể cả nút đồng bộ) và camera_input vẫn giữ ảnh cũ:
    # không nhớ ảnh đã lưu thì mỗi lần chạy lại sẽ ghi thêm một bản trùng vào dataset/
    photo_id = hashlib.md5(bytes_data).hexdigest()
    if st.session_state.get("saved_photo_id") == photo_id:
        st.caption("Ảnh này đã được lưu. Bấm 'Clear photo' rồi chụp ảnh mới.")
        return

    cv2_img = cv2.imdecode(np.frombuffer(bytes_data, np.uint8), cv2.IMREAD_COLOR)

    if cv2_img is None or cv2_img.size == 0:
        st.error("Không đọc được ảnh từ camera.")
        return

    with st.spinner("Đang detect khuôn mặt..."):
        faces = detect_faces(cv2_img)

    if not faces:
        st.error("Không tìm thấy khuôn mặt. Hãy chụp lại gần hơn / sáng hơn.")
        return

    # Lấy face lớn nhất
    best = max(faces, key=lambda f: f["facial_area"]["w"] * f["facial_area"]["h"])
    face_bgr, facial_area = best["face_bgr"], best["facial_area"]

    person_folder_path = os.path.join(DATASET_DIR, person_name.strip())
    success, path = _save_image(face_bgr, person_folder_path)

    if success:
        st.session_state["saved_photo_id"] = photo_id
        new_count = len([f for f in os.listdir(person_folder_path)
                       if os.path.isfile(os.path.join(person_folder_path, f))])
        st.success(f"Đã lưu ảnh: {os.path.basename(path)}", icon=":material/check_circle:")
        st.info(f"Tổng số ảnh hiện có: {new_count}/{TARGET_IMAGES_PER_PERSON}", icon=":material/photo_library:")

        st.image(
            cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB),
            caption=f"Khuôn mặt đã lưu ({facial_area['w']}x{facial_area['h']}px)",
            width="stretch",
        )
    else:
        st.error(f"Lỗi khi lưu ảnh: {path}")


def _sync_section():
    """Ảnh chụp chỉ nằm trong dataset/. Bước này giống `train_model.py --db`: embed dataset/, ghi vector
    vào PostgreSQL và tính lại ngưỡng Unknown một lần cho cả lô, không làm sau từng ảnh."""
    with ui.card(
        "Đồng bộ vector lên PostgreSQL",
        "Bấm sau khi chụp đủ ảnh. Ảnh mới cần detect + embed nên có thể mất vài phút; "
        "ảnh đã xử lý trước đó được lấy từ cache.",
        step=4,
    ):
        models = st.multiselect("Mô hình cần đồng bộ", MODEL_NAMES, default=available_models(SOURCE_NPZ),
                                key="sync_models")
        if not st.button("Đồng bộ lên DB", type="primary", icon=":material/cloud_upload:", disabled=not models):
            return

        try:
            with st.status("Đang đồng bộ...", expanded=True) as status:
                conn = get_pg_conn()
                faces_df = ensure_face_cache()
                if faces_df.empty:
                    raise ValueError("Không có ảnh hợp lệ trong dataset/")
                for model_name in models:
                    st.write(f"{model_name}: embed, ghi vector, tính lại ngưỡng Unknown...")
                    train_model.train(model_name, faces_df, conn)
                status.update(label="Đồng bộ xong", state="complete")
        except Exception as e:
            st.error(f"Đồng bộ thất bại: {e}")
        else:
            pg_models.clear()   # để trang Nhận diện thấy ngay các mô hình mới trong DB
            st.success(f"Đã đồng bộ {len(faces_df)} ảnh ({faces_df['person'].nunique()} người) "
                       f"cho {', '.join(models)}.")


# =========================
# PAGE 2: NHẬN DIỆN ẢNH UPLOAD
# =========================
def page_nhan_dien(model_name, source=SOURCE_NPZ):
    use_algo = source == SOURCE_ALGO
    header_meta = (
        [("Detector", DETECTOR_BACKEND), ("Embedding", BENCH_EMBEDDING), ("Thuật toán", model_name)]
        if use_algo
        else [("Detector", DETECTOR_BACKEND), ("Embedding", model_name), ("Bộ phân loại", "KNN")]
    )
    ui.page_header(
        "Nhận diện khuôn mặt",
        "Tải ảnh tĩnh để phát hiện khuôn mặt, trích xuất vector đặc trưng và phân loại danh tính.",
        meta=header_meta,
    )

    if model_name is None:
        st.error(
            "Chưa có model nào.\n\n"
            "Hãy chạy `python train_model.py` (SVM tuyến tính + KNN trên ArcFace) hoặc "
            "`python train_model.py --model ArcFace` (KNN trên cả dataset/).",
            icon=":material/warning:",
        )
        return
    if use_algo:
        if not algo_trained(model_name):
            st.warning(
                f"Thuật toán **{model_name}** chưa được train. Chạy `python train_model.py --algo {model_name}` "
                "(xong thì tải lại trang) rồi chọn lại."
            )
            return
        with st.spinner(f"Đang nạp mô hình {model_name}..."):
            algo_model, algo_meta = get_algo(model_name)
        knn_model = None
        db_pipeline = algo_meta.get("pipeline_fingerprint")
    else:
        algo_model = algo_meta = None
        knn_model = get_knn(model_name, source)
        db_pipeline = getattr(knn_model, "pipeline_fingerprint", None)
    if db_pipeline and db_pipeline != PIPELINE_FINGERPRINT:
        st.warning(
            f"Vector trong DB được tạo bằng pipeline `{db_pipeline}`, máy này dùng `{PIPELINE_FINGERPRINT}`. "
            "Kết quả nhận diện có thể sai."
        )

    left, right = st.columns([5, 7], gap="large")
    with left:
        with ui.card("Ảnh đầu vào", "Hỗ trợ JPG, JPEG, PNG; có thể có nhiều khuôn mặt trong cùng một ảnh."):
            uploaded_img = st.file_uploader("Chọn ảnh để nhận diện", type=["jpg", "jpeg", "png"],
                                            label_visibility="collapsed")
            if use_algo:
                st.caption(f"Thuật toán {model_name} trên {BENCH_EMBEDDING}; ngưỡng Unknown hiện ở phần kết quả.")
            else:
                thr = knn_model.threshold
                st.caption(
                    f"Mô hình {model_name} ({source}), K={knn_model.K}, ngưỡng Unknown = "
                    f"{'không dùng' if thr is None else round(thr, 3)} (khoảng cách Euclid trên embedding đã L2-normalize)."
                )
    with right:
        with ui.card("Kết quả nhận diện", emphasis=True):
            if uploaded_img is None:
                ui.empty_state(
                    "Chưa có ảnh để phân tích",
                    "Chọn một ảnh chân dung hoặc ảnh nhóm ở cột bên trái. Hệ thống sẽ vẽ khung khuôn mặt, "
                    "hiển thị tên nhận diện và bảng điểm tin cậy ngay tại đây.",
                )
            else:
                _recognize_upload(uploaded_img, model_name, knn_model, algo_model, algo_meta, source)


def _recognize_upload(uploaded_img, model_name, knn_model, algo_model=None, algo_meta=None, source=SOURCE_NPZ):
    use_algo = algo_model is not None
    bytes_data = uploaded_img.read()
    cv2_img = cv2.imdecode(np.frombuffer(bytes_data, np.uint8), cv2.IMREAD_COLOR)

    if cv2_img is None or cv2_img.size == 0:
        st.error("Không đọc được ảnh.")
        return

    # Detect faces
    with st.spinner("Đang phát hiện khuôn mặt..."):
        faces = detect_faces(cv2_img)

    if not faces:
        st.warning("Không phát hiện khuôn mặt nào trong ảnh.")
        st.image(cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB), width="stretch")
        return

    # Predict cho từng face
    recognized_count = 0
    unknown_count = 0
    details = []

    with st.spinner(f"Đang nhận diện {len(faces)} khuôn mặt..."):
        for face in faces:
            face_bgr, facial_area = face["face_bgr"], face["facial_area"]
            x, y, w, h = facial_area['x'], facial_area['y'], facial_area['w'], facial_area['h']

            if use_algo:
                name, confidence = predict_name_with_algo(face_bgr, algo_model, algo_meta)
                # KNN: hiển thị khoảng cách (= -độ tin cậy) cho giống các nguồn KNN khác; thuật toán khác: điểm tin cậy
                if model_name == "KNN":
                    score_col, score = "Khoảng cách", None if confidence is None else -confidence
                else:
                    score_col, score = "Độ tin cậy", confidence
            else:
                name, score = predict_name_from_face(face_bgr, model_name, knn_model)
                score_col = "Khoảng cách"
            details.append({"Tên": name, score_col: None if score is None else round(score, 3)})

            # Chọn màu theo theme: red-500 / emerald-500 (BGR cho OpenCV, RGB cho PIL)
            if name == "Unknown":
                box_color = (68, 68, 239)
                text_color = (239, 68, 68)
                unknown_count += 1
            else:
                box_color = (129, 185, 16)
                text_color = (16, 185, 129)
                recognized_count += 1

            draw_rounded_rectangle(
                cv2_img,
                (x, y),
                (x + w, y + h),
                color=box_color,
                thickness=3,
                radius=20,
            )

            cv2_img = draw_vietnamese_text(
                cv2_img,
                name,
                (x, max(y - 35, 0)),
                font_size=28,
                color=text_color
            )

    # Hiển thị kết quả
    c1, c2 = st.columns(2)
    c1.metric("Nhận diện được", recognized_count)
    c2.metric("Không xác định", unknown_count)

    st.image(
        cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB),
        caption="Kết quả nhận diện",
        width="stretch",
    )
    if use_algo:
        thr = algo_meta.get("threshold")
        if thr is None:
            thr_text = "không dùng"
        elif model_name == "KNN":
            thr_text = f"khoảng cách > {-thr:.3f} thì là Unknown (Euclid trên embedding đã L2-normalize)"
        else:
            thr_text = f"độ tin cậy < {thr:.3f} thì là Unknown (thang điểm riêng của {model_name}, không so sánh với thuật toán khác)"
        st.caption(
            f"Thuật toán {model_name} trên {BENCH_EMBEDDING}, huấn luyện {algo_meta.get('n_train', '?')} ảnh / "
            f"{algo_meta.get('n_classes', '?')} người ({algo_meta.get('trained_at', '?')}). Ngưỡng Unknown: {thr_text}."
        )
        if model_name in SATURATED_CONFIDENCE:
            st.caption(
                f"⚠️ Xác suất đầu ra của {model_name} gần như luôn bằng 1 (bão hòa) nên ngưỡng Unknown gần như không loại được ai: "
                "người lạ hầu hết vẫn bị gán thành một người quen (báo cáo mục 7.1 và 7.3)."
            )
    else:
        thr = knn_model.threshold
        st.caption(
            f"Mô hình {model_name} ({source}), K={knn_model.K}, ngưỡng Unknown = "
            f"{'không dùng' if thr is None else round(thr, 3)} (khoảng cách Euclid trên embedding đã L2-normalize)."
        )
    st.dataframe(pd.DataFrame(details), hide_index=True, width="stretch")


# =========================
# PAGE 3: SO SÁNH MÔ HÌNH
# =========================
def _results_path(name):
    return os.path.join(RESULTS_DIR, name)


def page_so_sanh_embedding():
    """Phụ lục: so sánh 9 embedding (cùng dùng KNN), số liệu từ benchmark_embeddings.py trên 62 người LFW."""
    if not os.path.exists(_results_path("metrics.csv")):
        st.error("Chưa có kết quả. Hãy chạy `python benchmark_embeddings.py` rồi `python plot_results.py --kind embeddings`.")
        return

    metrics = pd.read_csv(_results_path("metrics.csv"))
    best = []
    if os.path.exists(_results_path("best_models.json")):
        with open(_results_path("best_models.json"), encoding="utf-8") as f:
            best = json.load(f)
    if os.path.exists(_results_path("run_info.json")):
        with open(_results_path("run_info.json"), encoding="utf-8") as f:
            info = json.load(f)
        ui.run_strip(
            f"Phụ lục 9 bộ embedding DeepFace (cùng dùng KNN trên LFW): "
            f"<strong>{info['n_people']} người</strong>, <strong>{info['n_images']} ảnh</strong> "
            f"(train {info['n_train']} / test {info['n_test']}), K={info['K']}, detector {info['detector']}. "
            f"CPU: {info['processor']} ({info['cpu_count']} luồng)."
        )
    else:
        ui.run_strip("Phụ lục: so sánh 9 bộ embedding của DeepFace, cả 9 đều dùng KNN (benchmark_embeddings.py).")

    fps = pd.read_csv(_results_path("fps.csv")) if os.path.exists(_results_path("fps.csv")) else None

    top = metrics.loc[metrics["f1_macro"].idxmax()]
    kpis = [
        ("Số mô hình", str(len(metrics)), "DeepFace + KNN"),
        ("Tốt nhất theo F1", best[0] if best else top["model"], "Xếp hạng 1"),
        ("F1 cao nhất", f"{top['f1_macro']:.4f}", top["model"]),
    ]
    if fps is not None and "fps_end_to_end" in fps:
        fastest = fps.loc[fps["fps_end_to_end"].idxmax()]
        kpis.append(("FPS end-to-end cao nhất", f"{fastest['fps_end_to_end']:.2f}", fastest["model"]))
    ui.kpi_strip(kpis)

    tab_metrics, tab_fps, tab_charts, tab_fail = st.tabs(["Độ đo", "Tốc độ", "Biểu đồ", "Ca nhận diện sai"])

    with tab_metrics:
        with ui.card("6 độ đo trên tập test"):
            score_cols = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "top3_accuracy"]
            st.dataframe(
                metrics.round(4),
                hide_index=True,
                width="stretch",
                column_config={
                    c: st.column_config.ProgressColumn(c, min_value=0.0, max_value=1.0, format="%.4f")
                    for c in score_cols if c in metrics
                },
            )
            if best:
                st.caption("2 mô hình tốt nhất theo F1:")
                ui.pills(best[:2], tone="jade")

    with tab_fps:
        if fps is None:
            st.info("Chưa có số liệu FPS. Chạy `python benchmark.py` không kèm `--skip-fps`.")
        else:
            with ui.card("Tốc độ (FPS)", "fps_embed_knn: chỉ embed + KNN. fps_end_to_end: gồm cả detect bằng RetinaFace."):
                st.dataframe(fps.round(2), hide_index=True, width="stretch")

    with tab_charts:
        for fname, caption in [
            ("f1_ranking.png", "Xếp hạng theo F1"),
            ("metrics_heatmap.png", "6 độ đo của 9 embedding"),
            ("speed_vs_f1.png", "Độ chính xác so với tốc độ"),
            ("time_breakdown.png", "Thời gian từng bước"),
            ("failure_breakdown.png", "Các loại ca lỗi"),
        ]:
            if os.path.exists(_results_path(fname)):
                with ui.card(caption):
                    st.image(_results_path(fname), width="stretch")

    with tab_fail:
        with ui.card("Các trường hợp nhận diện sai",
                     "Mỗi ảnh: bên trái là ảnh test, bên phải là mẫu train gần nhất thuộc lớp bị dự đoán nhầm."):
            models = list(metrics["model"])
            model = st.selectbox("Chọn mô hình", models, index=models.index(best[0]) if best else 0)
            fail_dir = os.path.join(RESULTS_DIR, "failures", model)
            if os.path.isdir(fail_dir):
                files = sorted(os.listdir(fail_dir))[:12]
                cols = st.columns(3)
                for i, fn in enumerate(files):
                    cols[i % 3].image(os.path.join(fail_dir, fn), width="stretch")
            else:
                st.info("Chưa có ảnh lỗi cho mô hình này.")


def page_so_sanh_algo():
    """So sánh 10 thuật toán phân loại trên cùng embedding, số liệu và biểu đồ từ benchmark.py + plot_results.py."""
    path = lambda name: os.path.join(ALGO_RESULTS_DIR, name)
    needed = ["metrics.csv", "cv.csv", "timing.csv", "best_algorithms.json"]
    if not all(os.path.exists(path(f)) for f in needed):
        st.error("Chưa có kết quả. Hãy chạy `python benchmark.py` rồi `python plot_results.py`.")
        return

    metrics, cv, timing = (pd.read_csv(path(f)) for f in ("metrics.csv", "cv.csv", "timing.csv"))
    with open(path("best_algorithms.json"), encoding="utf-8") as f:
        best = json.load(f)
    info = {}
    if os.path.exists(path("run_info.json")):
        with open(path("run_info.json"), encoding="utf-8") as f:
            info = json.load(f)
        ui.run_strip(
            f"Embedding <strong>{info['embedding']}</strong> cố định cho cả {len(metrics)} thuật toán. "
            f"Dữ liệu: <strong>{info['n_people']} người</strong>, <strong>{info['n_images']} ảnh</strong> "
            f"(train {info['n_train']} / test {info['n_test']}, chia 80/20 phân tầng, seed {info['seed']}). "
            f"CPU: {info['processor']} ({info['cpu_count']} luồng)."
        )

    top = metrics.loc[metrics["f1_macro"].idxmax()]
    kpis = [
        ("Số thuật toán", str(len(metrics)), f"Trên {BENCH_EMBEDDING}"),
        ("Đứng đầu theo F1", best["best"][0] if best.get("best") else top["algorithm"], "Theo quy tắc xếp hạng"),
        ("F1 cao nhất", f"{top['f1_macro']:.4f}", top["algorithm"]),
    ]
    if "fps_end_to_end" in timing.columns:
        fastest = timing.loc[timing["fps_end_to_end"].idxmax()]
        kpis.append(("FPS end-to-end cao nhất", f"{fastest['fps_end_to_end']:.2f}", fastest["algorithm"]))
    ui.kpi_strip(kpis)

    tab_metrics, tab_speed, tab_charts, tab_fail = st.tabs([
        "Độ đo & CV",
        "Tốc độ",
        "Biểu đồ",
        "Ca nhận diện sai",
    ])

    with tab_metrics:
        with ui.card("6 độ đo trên tập test (một lần chia)"):
            cols = ["algorithm", "accuracy", "precision_macro", "recall_macro", "f1_macro", "top3_accuracy", "cohen_kappa"]
            score_cols = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "top3_accuracy", "cohen_kappa"]
            st.dataframe(
                metrics[cols].round(4),
                hide_index=True,
                width="stretch",
                column_config={
                    c: st.column_config.ProgressColumn(c, min_value=0.0, max_value=1.0, format="%.4f")
                    for c in score_cols if c in metrics
                },
            )
            msg = f"2 thuật toán đứng đầu theo quy tắc đặt trước: **{best['best'][0]}**, **{best['best'][1]}**."
            if best.get("indistinguishable"):
                msg += " Chênh lệch giữa hai thuật toán này nhỏ hơn độ lệch chuẩn của 5-fold CV, nên chưa thể nói thuật toán nào tốt hơn."
            st.success(msg)

        with ui.card(
            "5-fold cross-validation",
            "Trung bình và độ lệch chuẩn (ddof = 1) trên 5 fold. Khi các thuật toán chênh nhau ít hơn độ lệch chuẩn thì thứ hạng không chắc chắn.",
        ):
            st.dataframe(cv.round(4), hide_index=True, width="stretch")

    with tab_speed:
        shared = info.get("timing", {}).get("shared")
        timing_desc = (
            "predict_ms: một vector chỉ lấy nhãn; scores_ms: lấy thêm độ tin cậy (cần để loại Unknown). "
            + (f"Detect {shared['detect_ms']:.0f} ms và embed {shared['embed_ms']:.0f} ms mỗi ảnh là chi phí chung cho cả 10 thuật toán, "
               "nên FPS end-to-end gần như bằng nhau." if shared else "")
        )
        with ui.card("Tốc độ xử lý và kích thước mô hình", timing_desc):
            tcols = ["algorithm", "fit_s", "predict_ms", "scores_ms", "model_mb", "fps_embed_classify", "fps_end_to_end"]
            st.dataframe(timing[[c for c in tcols if c in timing.columns]].round(3), hide_index=True, width="stretch")

    with tab_charts:
        wide_charts = [
            ("f1_ranking.png", "Xếp hạng F1"),
            ("metrics_heatmap.png", "6 độ đo trên 10 thuật toán"),
            ("speed_vs_f1.png", "Độ chính xác so với tốc độ"),
            ("time_and_size.png", "Chi phí thời gian và dung lượng"),
            ("failure_breakdown.png", "Các loại ca lỗi"),
            ("overlap_hist.png", "Một mẫu bị sai bởi bao nhiêu thuật toán"),
        ]
        for fname, caption in wide_charts:
            if os.path.exists(path(fname)):
                with ui.card(caption):
                    st.image(path(fname), width="stretch")

        cm_charts = [
            (f"confusion_{a}.png", f"Ma trận nhầm lẫn: {a}")
            for a in best["best"]
            if os.path.exists(path(f"confusion_{a}.png"))
        ]
        if cm_charts:
            cols_cm = st.columns(len(cm_charts), gap="medium")
            for col, (fname, caption) in zip(cols_cm, cm_charts):
                with col, ui.card(caption):
                    st.image(path(fname), width="stretch")

    with tab_fail:
        with ui.card(
            "Các trường hợp nhận diện sai",
            "Mỗi ảnh: bên trái là ảnh test, bên phải là mẫu train gần nhất thuộc người bị dự đoán nhầm. "
            "'_all_wrong' là các mẫu mà cả 10 thuật toán cùng sai.",
        ):
            options = list(metrics["algorithm"]) + (["_all_wrong"] if os.path.isdir(path(os.path.join("failures", "_all_wrong"))) else [])
            choice = st.selectbox("Chọn thuật toán", options, index=options.index(best["best"][0]) if best["best"][0] in options else 0)
            fail_dir = path(os.path.join("failures", choice))
            if os.path.isdir(fail_dir):
                cols_ui = st.columns(3)
                for i, fn in enumerate(sorted(os.listdir(fail_dir))[:12]):
                    cols_ui[i % 3].image(os.path.join(fail_dir, fn), width="stretch")
            else:
                st.info("Chưa có ảnh lỗi cho lựa chọn này.")


def page_so_sanh():
    ui.page_header(
        "So sánh các mô hình",
        "Đánh giá 10 thuật toán phân loại trên embedding ArcFace và phụ lục so sánh 9 bộ embedding.",
        meta=[("Embedding chính", BENCH_EMBEDDING), ("Thuật toán demo", " / ".join(DEMO_ALGORITHMS))],
    )
    tab_algo, tab_embed = st.tabs(["10 thuật toán phân loại", "Phụ lục: 9 embedding"])
    with tab_algo:
        page_so_sanh_algo()
    with tab_embed:
        page_so_sanh_embedding()


# =========================
# PAGE 4: NHẬN DIỆN REALTIME (webcam)
# =========================
def page_realtime(model_name):
    """Phần mỏng: kiểm tra model rồi giao cho realtime_page.render (import lười, thiếu streamlit-webrtc thì báo lệnh cài)."""
    ui.page_header(
        "Nhận diện realtime",
        "Phát hiện và nhận diện khuôn mặt trực tiếp qua webcam trình duyệt với theo dõi khung theo thời gian thực.",
        meta=[("Detector", REALTIME_DETECTOR), ("Embedding", BENCH_EMBEDDING), ("Thuật toán", model_name)],
    )
    if not algo_models():
        st.error(
            "Chưa có model nào.\n\nHãy chạy `python train_model.py` (SVM tuyến tính + KNN trên ArcFace).",
            icon=":material/warning:",
        )
        return
    if not algo_trained(model_name):
        st.warning(
            f"Thuật toán **{model_name}** chưa được train. Chạy `python train_model.py --algo {model_name}` "
            "(xong thì tải lại trang) rồi chọn lại."
        )
        return
    try:
        import realtime_page
    except ImportError as e:
        st.error(f"Thiếu thư viện cho webcam ({e}). Cài bằng `pip install streamlit-webrtc av`.", icon=":material/warning:")
        return
    with st.spinner(f"Đang nạp mô hình {model_name}..."):
        model, meta = get_algo(model_name)
    realtime_page.render(model_name, model, meta, heavy=model_name in HEAVY_ALGOS, saturated=model_name in SATURATED_CONFIDENCE)


# =========================
# MAIN
# =========================
def main():
    ui.sidebar_brand()
    ui.sidebar_nav_anchor("Chức năng")
    choice = st.sidebar.radio(
        "Chọn chức năng",
        ["Chụp ảnh", "Nhận diện", "Nhận diện realtime", "So sánh mô hình"],
        label_visibility="collapsed",
    )

    model_name = None
    source = SOURCE_NPZ
    if choice == "Nhận diện":
        st.sidebar.divider()
        sources = ([SOURCE_ALGO] if algo_models() else []) + [SOURCE_NPZ] + ([SOURCE_PG] if pg_models() else [])
        if len(sources) > 1:   # SOURCE_PG chỉ hiện khi PostgreSQL đang chạy và đã có dữ liệu
            source = st.sidebar.radio("Nguồn mô hình", sources)
        if source == SOURCE_ALGO:
            # đủ 10 thuật toán, 2 thuật toán demo ở đầu; thuật toán chưa train vẫn hiện nhưng có nhãn "(chưa train)"
            model_name = st.sidebar.selectbox("Thuật toán", classifiers.display_order(), format_func=algo_label)
            ui.sidebar_specs(
                "Cấu hình nhận diện",
                [("Embedding", BENCH_EMBEDDING), ("Thuật toán", model_name), ("Detector", DETECTOR_BACKEND)],
            )
        else:
            models = available_models(source)
            if models:
                model_name = st.sidebar.selectbox("Mô hình embedding", models)
                ui.sidebar_specs(
                    "Cấu hình nhận diện",
                    [("Model", model_name), ("Nguồn", source), ("Detector", DETECTOR_BACKEND)],
                )

    rt_model = None
    if choice == "Nhận diện realtime":   # khối riêng, không đụng khối "Nhận diện" ở trên
        st.sidebar.divider()
        rt_model = st.sidebar.selectbox("Thuật toán", classifiers.display_order(), format_func=algo_label, key="rt_algo")
        ui.sidebar_specs(
            "Cấu hình realtime",
            [("Embedding", BENCH_EMBEDDING), ("Thuật toán", rt_model), ("Detector", REALTIME_DETECTOR)],
        )

    if choice == "Chụp ảnh":
        page_chup_anh()
    elif choice == "Nhận diện":
        page_nhan_dien(model_name, source)
    elif choice == "Nhận diện realtime":
        page_realtime(rt_model)
    else:
        page_so_sanh()


if __name__ == "__main__":
    main()
