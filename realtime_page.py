"""Trang Streamlit "🎥 Nhận diện realtime" (docs/realtime/PHASE_3_TRANG_STREAMLIT.md).

Tách khỏi app.py để app.py chỉ thêm một mục menu và một hàm mỏng; tách khỏi realtime.py để realtime_demo.py chạy được
mà không cần cài streamlit-webrtc. `RealtimeProcessor` KHÔNG gọi st.*: nó chạy ở luồng của thư viện streamlit-webrtc.
Model và predictor được nạp ở luồng script (app.py) rồi truyền vào.
"""
import csv
import os
import threading
import time
from collections import deque

import av
import numpy as np
import streamlit as st
from aiortc.codecs import h264, vpx
from aiortc.contrib.media import MediaRelay
from aiortc.rate import RemoteBitrateEstimator
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

import config  # noqa: F401  (trước deepface)
from config import (
    BENCH_EMBEDDING, REALTIME_DETECTOR, RESULTS_DIR, RT_DETECT_WIDTH, RT_EMBED_EVERY_S, RT_MAX_EMBEDS_PER_CYCLE,
    RT_MIN_FACE, RT_THRESHOLD_OFFSET, RT_THRESHOLD_SLIDER, RT_VOTE_LEN,
)
from realtime import RealtimeRecognizer
from recognition import draw_results
import ui

IDLE_TIMEOUT_S = 30   # worker tự dừng nếu stream bị bỏ mà không báo (chuyển trang, đóng tab)
RTC_CONFIGURATION = {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}   # STUN chỉ để thương lượng kết nối
VIDEO_BPS = 2_500_000       # mức sàn mỗi chiều; app chạy trên localhost / mạng LAN, không phải đường truyền hẹp
VIDEO_MAX_BPS = 4_000_000


def _raise_video_bitrate():
    """aiortc ước lượng băng thông rất thấp (vài trăm kbps), trình duyệt nghe theo và thu hình 1280×720 xuống còn
    320×180 trước khi gửi. Đặt mức sàn cho cả chiều gửi lên (REMB) và chiều trả về (bộ mã hoá VP8/H.264)."""
    original = RemoteBitrateEstimator.add
    if not getattr(original, "_has_floor", False):   # Streamlit nạp lại module: không bọc chồng nhiều lớp
        def add(self, *args, **kwargs):
            remb = original(self, *args, **kwargs)
            return None if remb is None else (max(remb[0], VIDEO_BPS), remb[1])

        add._has_floor = True
        RemoteBitrateEstimator.add = add
    for codec in (vpx, h264):
        codec.MIN_BITRATE = codec.DEFAULT_BITRATE = VIDEO_BPS
        codec.MAX_BITRATE = VIDEO_MAX_BPS


_raise_video_bitrate()


def _keep_only_latest_frame():
    """streamlit-webrtc nối các track qua MediaRelay với hàng đợi không giới hạn. Python xử lý chậm hơn camera một chút
    là khung hình dồn lại và video trễ dần (đo được hơn 10 giây). buffered=False: chỉ giữ khung mới nhất, bỏ khung cũ."""
    original = MediaRelay.subscribe
    if getattr(original, "_latest_only", False):
        return

    def subscribe(self, track, buffered=True):
        return original(self, track, buffered and track.kind != "video")

    subscribe._latest_only = True
    MediaRelay.subscribe = subscribe


_keep_only_latest_frame()


class RealtimeProcessor(VideoProcessorBase):
    """recv chỉ làm việc nhẹ: đẩy frame cho worker rồi vẽ kết quả MỚI NHẤT lên frame. Việc nặng ở RealtimeRecognizer."""

    def __init__(self, predictor, params):
        self.recognizer = RealtimeRecognizer(predictor, idle_timeout=IDLE_TIMEOUT_S, **params)
        self.recognizer.start()   # model đã nạp sẵn ở luồng script (warm_up), nên bước này nhanh
        self._times = deque(maxlen=30)
        self.frame_size = "-"

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")   # BGR: đúng quy ước DeepFace, không đổi sang RGB
        self.frame_size = f"{img.shape[1]}×{img.shape[0]}"   # cỡ thật nhận được, có thể nhỏ hơn cỡ đã xin
        self.recognizer.submit(img)
        # cỡ chữ theo độ rộng frame (26 px ở 640), để nhãn không bé đi khi camera trả 1280×720
        draw_results(img, self.recognizer.latest().results, font_size=max(26, round(26 * img.shape[1] / 640)))
        self._times.append(time.monotonic())
        return av.VideoFrame.from_ndarray(img, format="bgr24")

    @property
    def display_fps(self):
        t = list(self._times)
        return (len(t) - 1) / (t[-1] - t[0]) if len(t) > 1 and t[-1] > t[0] else 0.0

    def on_ended(self):
        self.recognizer.stop()


@st.cache_resource
def warm_up(detector):
    """Nạp detector và ArcFace ở luồng script (một lần mỗi tiến trình), để việc nạp chậm không chặn lúc kết nối WebRTC."""
    from face_pipeline import detect_faces, embed_face
    rng = np.random.default_rng(0)
    detect_faces(rng.integers(0, 255, (480, 640, 3), dtype=np.uint8), backend=detector)
    embed_face(rng.integers(0, 255, (112, 112, 3), dtype=np.uint8), BENCH_EMBEDDING)
    return True


LOG_FIELDS = ["timestamp", "scenario", "track_id", "name", "confidence", "box_w", "box_h", "display_fps", "worker_fps",
              "detect_ms", "embed_ms", "n_faces", "algo"]


def _write_log(path, scenario, algo, snap, display_fps):
    """Thêm các dòng của một nhịp vào file log (mỗi track một dòng; không có mặt nào thì một dòng trống để giữ mốc thời gian).
    Chạy ở luồng script (vòng số liệu), không ở recv, nên không làm chậm video."""
    s = snap.stats
    common = {"timestamp": f"{time.time():.3f}", "scenario": scenario, "display_fps": f"{display_fps:.1f}",
              "worker_fps": f"{s.get('worker_fps', 0):.2f}", "detect_ms": f"{s.get('detect_ms', 0):.1f}",
              "embed_ms": f"{s.get('embed_ms', 0):.1f}", "n_faces": len(snap.results), "algo": algo}
    rows = [{**common, "track_id": r.track_id, "name": r.name, "confidence": "" if r.confidence is None else f"{r.confidence:.6f}",
             "box_w": r.box[2], "box_h": r.box[3]} for r in snap.results] or [common]
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            w.writeheader()
        w.writerows(rows)


def _settings(model_name):
    """Thanh chỉnh nâng cao. Trả về (params cho RealtimeRecognizer.update_params, extra: offset ngưỡng và cấu hình log)."""
    with st.expander("Cài đặt nâng cao"):
        span, step = RT_THRESHOLD_SLIDER.get(model_name, (0.2, 0.01))
        offset = st.slider("Độ nhạy Unknown (cộng vào ngưỡng)", -span, span, float(RT_THRESHOLD_OFFSET.get(model_name, 0.0)), step,
                           key=f"rt_offset_{model_name}", format="%.4f",
                           help="Dương = ngưỡng cao hơn = nhiều Unknown hơn, ít người lạ lọt vào; âm thì ngược lại. 0 = ngưỡng của model. "
                                "Thang điểm riêng của từng thuật toán. Chỉ áp dụng cho trang này, trang upload không đổi.")
        log_on = st.checkbox("Ghi log phiên này", key="rt_log_on",
                             help="Mỗi 0,5 giây ghi các khung đang thấy vào results/realtime/live_log_<giờ>.csv")
        scenario = st.text_input("Kịch bản (ghi vào log)", key="rt_scenario", placeholder="ví dụ: S1 một người quen, sáng")
        params = {
            "detect_width": st.slider("Độ rộng ảnh khi detect (px)", 320, 960, RT_DETECT_WIDTH, 160, key="rt_detect_width",
                                      help="Nhỏ hơn thì detect nhanh hơn nhưng khó thấy mặt nhỏ."),
            "min_face": st.slider("Mặt nhỏ nhất (px)", 30, 150, RT_MIN_FACE, 10, key="rt_min_face",
                                  help="Mặt có cạnh nhỏ hơn giá trị này bị bỏ qua."),
            "embed_every_s": st.slider("Nhận diện lại mỗi ... giây", 0.5, 3.0, RT_EMBED_EVERY_S, 0.5, key="rt_embed_every"),
            "max_embeds_per_cycle": st.slider("Số mặt tối đa nhận diện mỗi vòng", 1, 3, RT_MAX_EMBEDS_PER_CYCLE,
                                              key="rt_max_embeds"),
            "vote_len": st.slider("Số kết quả dùng bỏ phiếu", 3, 9, RT_VOTE_LEN, key="rt_vote_len"),
        }
    return params, {"offset": offset, "log_on": log_on, "scenario": scenario}


def render(model_name, model, meta, heavy=False, saturated=False):
    """Vẽ trang. model, meta: kết quả classifiers.load đã nạp ở app.py (get_algo)."""
    from recognition import make_algo_predictor

    trained_detector = (meta.get("pipeline_fingerprint") or "").split("detector=")[-1].split(";")[0]
    if trained_detector and trained_detector != REALTIME_DETECTOR:
        st.info(f"Model được train trên crop {trained_detector}, realtime dùng {REALTIME_DETECTOR} cho nhanh. "
                "Đo trên ảnh chưa từng train: detector này bỏ sót khoảng 4% ảnh tĩnh, còn ảnh tìm thấy mặt thì nhận đúng "
                "gần bằng RetinaFace (xem docs/realtime/PHASE_4_TINH_CHINH.md mục 7.4).")
    if heavy:
        st.warning(f"{model_name} là mô hình rất nặng (nạp chậm, tốn RAM), nên không phù hợp cho realtime.")
    if saturated:
        st.warning(f"⚠️ Xác suất đầu ra của {model_name} gần như luôn bằng 1 (bão hòa) nên ngưỡng Unknown gần như không loại được ai.")
    if model_name == "SVM-linear":
        st.caption("Ngưỡng Unknown của SVM-linear rất sát (điểm tin cậy gần như không đổi), nên người quen đôi khi bị gán "
                   "\"Unknown\". KNN ít gặp hơn (xem docs/realtime/PHASE_2_LOI_REALTIME.md mục 8).")

    params, extra = _settings(model_name)
    with st.spinner("Đang nạp detector và ArcFace..."):
        warm_up(REALTIME_DETECTOR)
    predictor = make_algo_predictor(model, meta, threshold_offset=extra["offset"])

    with ui.card(
        "Luồng webcam trực tiếp",
        "Cho phép trình duyệt dùng camera rồi bấm START. Nhãn xuất hiện sau khoảng 1 giây; camera chỉ chạy trên localhost hoặc HTTPS.",
        emphasis=True,
    ):
        ctx = webrtc_streamer(
            key=f"rt-{model_name}",   # đổi thuật toán thì stream mới, mỗi stream đúng một recognizer
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=RTC_CONFIGURATION,
            media_stream_constraints={"video": {"width": {"ideal": 1280}, "height": {"ideal": 720}}, "audio": False},
            video_processor_factory=lambda: RealtimeProcessor(predictor, params),
            async_processing=True,
        )

    debug = st.sidebar.checkbox("Chế độ gỡ lỗi (đếm thread)", key="rt_debug")
    with ui.card("Thông số hoạt động", "Cập nhật trực tiếp mỗi 0,5 giây sau khi bấm START."):
        row1 = st.columns(3)
        row2 = st.columns(3)
        holders = [c.empty() for c in (*row1, *row2)]
        for holder, label in zip(
            holders,
            ["Độ phân giải", "Số mặt", "FPS hiển thị", "FPS nhận diện", "Detect (ms)", "Embed + phân loại (ms)"],
        ):
            holder.metric(label, "—")
        error_box, debug_box = st.empty(), st.empty()
    if extra["log_on"]:
        if "rt_log_path" not in st.session_state:
            os.makedirs(os.path.join(RESULTS_DIR, "realtime"), exist_ok=True)
            st.session_state["rt_log_path"] = os.path.join(RESULTS_DIR, "realtime", f"live_log_{time.strftime('%Y%m%d_%H%M%S')}.csv")
        st.caption(f"Đang ghi log vào `{st.session_state['rt_log_path']}`")
    else:
        st.session_state.pop("rt_log_path", None)   # tắt rồi bật lại thì sang file mới

    while ctx.state.playing:
        proc = ctx.video_processor
        if proc is not None:
            proc.recognizer.update_params(**params)   # kéo thanh trượt có hiệu lực ngay, không khởi động lại stream
            proc.recognizer.predictor.threshold_offset = extra["offset"]
            snap = proc.recognizer.latest()
            s = snap.stats
            values = [("Độ phân giải", proc.frame_size), ("Số mặt", str(s.get("n_faces", 0))),
                      ("FPS hiển thị", f"{proc.display_fps:.1f}"),
                      ("FPS nhận diện", f"{s.get('worker_fps', 0):.1f}"),
                      ("Detect (ms)", f"{s.get('detect_ms', 0):.0f}"), ("Embed + phân loại (ms)", f"{s.get('embed_ms', 0):.0f}")]
            for holder, (label, value) in zip(holders, values):
                holder.metric(label, value)
            if extra["log_on"]:
                _write_log(st.session_state["rt_log_path"], extra["scenario"], model_name, snap, proc.display_fps)
            if s.get("error"):
                error_box.error(f"Worker nhận diện đã dừng vì lỗi: {s['error']}. Video vẫn chạy nhưng không có khung.")
            elif s.get("predict_errors", 0) >= 3:
                error_box.warning("Bộ phân loại đang báo lỗi nên chưa có nhãn nào (xem dòng 'Error predicting' trong cửa sổ chạy streamlit).")
            else:
                error_box.empty()
            if debug:
                workers = [t.name for t in threading.enumerate() if t.name == "realtime-worker"]
                debug_box.caption(f"threading.active_count() = {threading.active_count()}; worker nhận diện đang chạy: {len(workers)}")
        time.sleep(0.5)
