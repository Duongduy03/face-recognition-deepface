"""Lõi nhận diện realtime: tracker theo IoU, bỏ phiếu và một worker thread (docs/realtime/PHASE_2_LOI_REALTIME.md mục 5).

Nguyên tắc: luồng video KHÔNG BAO GIỜ chờ nhận diện. Luồng video gọi `submit(frame)` (chỉ giữ frame mới nhất) và
`latest()` (kết quả mới nhất, bất biến); việc nặng (detect, embed, classify) chạy ở MỘT worker duy nhất.

Module không import streamlit. `Tracker` và `iou` là hàm/class thuần, kiểm thử được bằng khung giả không cần model:

    python -m realtime --selftest

deepface/TensorFlow chỉ được nạp khi tạo RealtimeRecognizer (import lười), nên --selftest chạy ngay.
"""
import config  # noqa: F401  (phải đứng trước deepface)
import itertools
import threading
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np

from config import (
    REALTIME_DETECTOR, RT_BOX_SMOOTH, RT_DETECT_WIDTH, RT_EMBED_EVERY_S, RT_IOU_MATCH, RT_MAX_AGE_S,
    RT_MAX_EMBEDS_PER_CYCLE, RT_MIN_FACE, RT_MIN_VOTES, RT_VOTE_LEN, BENCH_EMBEDDING,
)

DEFAULT_PARAMS = {
    "detect_width": RT_DETECT_WIDTH,
    "min_face": RT_MIN_FACE,
    "embed_every_s": RT_EMBED_EVERY_S,
    "max_embeds_per_cycle": RT_MAX_EMBEDS_PER_CYCLE,
    "vote_len": RT_VOTE_LEN,
    "min_votes": RT_MIN_VOTES,
    "iou_match": RT_IOU_MATCH,
    "max_age_s": RT_MAX_AGE_S,
    "box_smooth": RT_BOX_SMOOTH,
}
UNKNOWN_RETRY_S = 0.5      # track đang là Unknown: thử nhận diện lại sau ngần này giây (mặt có thể quay thẳng)
AREA_CHANGE = 0.5          # diện tích khung đổi hơn 50% so với lần embed gần nhất thì embed lại
MAX_CONSECUTIVE_ERRORS = 20


# =========================
# TRACKER (thuần, không cần model)
# =========================
def iou(a, b):
    """IoU của hai khung (x, y, w, h)."""
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = min(ax2, bx2) - max(a[0], b[0])
    ih = min(ay2, by2) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


@dataclass
class Track:
    id: int
    box: tuple                        # (x, y, w, h) đã làm mượt, toạ độ frame gốc
    created_t: float
    last_seen_t: float
    detect_conf: float = 0.0
    confidence: float | None = None
    votes: deque = field(default_factory=lambda: deque(maxlen=RT_VOTE_LEN))
    last_embed_t: float = float("-inf")
    last_embed_area: float = 0.0
    n_embeds: int = 0

    def label(self, min_votes):
        """Tên được nhiều phiếu nhất nếu có ít nhất min_votes phiếu, ngược lại "" (chưa chắc)."""
        if not self.votes:
            return ""
        name, n = Counter(self.votes).most_common(1)[0]
        return name if n >= min_votes else ""


class Tracker:
    """Ghép khung detect với track cũ theo IoU (tham lam), làm mượt khung, quyết định mặt nào cần embed lại."""

    def __init__(self, params=None):
        self.p = dict(DEFAULT_PARAMS if params is None else params)
        self.tracks = []
        self._ids = itertools.count(1)

    def update(self, detections, now):
        """detections: list dict {"box": (x, y, w, h), "conf": float, "face_bgr": ảnh hoặc None}.

        Trả về (active, to_embed): active = các track còn sống (đã khớp trong vòng này hoặc chưa quá max_age_s);
        to_embed = list (track, detection) cần embed trong vòng này, tối đa max_embeds_per_cycle, ưu tiên track chưa đủ
        phiếu rồi track lâu chưa được làm mới nhất.
        """
        p = self.p
        pairs = sorted(
            ((iou(t.box, d["box"]), ti, di) for ti, t in enumerate(self.tracks) for di, d in enumerate(detections)),
            reverse=True,
        )
        used_t, used_d, matched = set(), set(), {}
        for score, ti, di in pairs:
            if score < p["iou_match"]:
                break
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            matched[ti] = di

        a = p["box_smooth"]
        for ti, di in matched.items():
            t, d = self.tracks[ti], detections[di]
            t.box = tuple(a * o + (1 - a) * n for o, n in zip(t.box, d["box"]))
            t.last_seen_t = now
            t.detect_conf = d["conf"]
        det_of = {self.tracks[ti].id: detections[di] for ti, di in matched.items()}
        for di, d in enumerate(detections):
            if di not in used_d:
                t = Track(id=next(self._ids), box=tuple(float(v) for v in d["box"]), created_t=now, last_seen_t=now,
                          detect_conf=d["conf"], votes=deque(maxlen=p["vote_len"]))
                self.tracks.append(t)
                det_of[t.id] = d

        self.tracks = [t for t in self.tracks if now - t.last_seen_t <= p["max_age_s"]]

        candidates = []
        for t in self.tracks:
            d = det_of.get(t.id)
            if d is None or d.get("face_bgr") is None:
                continue
            priority = self._priority(t, now)
            if priority is not None:
                candidates.append((priority, t.last_embed_t, t.id, t, d))
        candidates.sort(key=lambda c: c[:3])
        to_embed = [(t, d) for _, _, _, t, d in candidates[:p["max_embeds_per_cycle"]]]
        return list(self.tracks), to_embed

    def _priority(self, t, now):
        """None = chưa cần embed; số nhỏ hơn = gấp hơn."""
        p = self.p
        if len(t.votes) < p["min_votes"]:
            return 0                                    # chưa đủ phiếu để có nhãn
        age = now - t.last_embed_t
        area = t.box[2] * t.box[3]
        if t.last_embed_area > 0 and abs(area / t.last_embed_area - 1) > AREA_CHANGE:
            return 1                                    # mặt lại gần hoặc ra xa nhiều
        if t.label(p["min_votes"]) == "Unknown" and age > UNKNOWN_RETRY_S:
            return 1
        if age > p["embed_every_s"]:
            return 2
        return None

    def record(self, track, name, confidence, now):
        """Thêm kết quả một lần embed vào phiếu của track."""
        track.votes.append(name)
        track.confidence = confidence
        track.last_embed_t = now
        track.last_embed_area = track.box[2] * track.box[3]
        track.n_embeds += 1


# =========================
# WORKER
# =========================
@dataclass(frozen=True)
class Snapshot:
    """Kết quả bất biến mà luồng video đọc: results là tuple các FaceResult (khung đã quy về frame gốc)."""
    results: tuple
    frame_shape: tuple
    stats: dict
    frame_t: float = 0.0       # thời điểm (time.monotonic) frame được nhận ở submit


class RealtimeRecognizer:
    """Một worker thread: frame mới nhất -> thu nhỏ -> detect -> tracker -> Snapshot. Embed + phân loại (chậm, gần 1 giây)
    chạy ở một luồng phụ để khung vẫn bám theo mặt trong lúc chờ tên; mỗi lúc chỉ một lô đang chạy.

    predictor: hàm face_bgr -> (tên, độ tin cậy) (recognition.make_algo_predictor). Model do bên ngoài nạp và truyền vào;
    module này không dùng streamlit hay st.cache_resource.
    """

    def __init__(self, predictor, detector=None, idle_timeout=None, **params):
        """idle_timeout (giây): worker tự dừng nếu quá ngần này giây không có frame mới (an toàn khi stream bị bỏ mà không
        gọi stop(), tránh thread mồ côi). None = không giới hạn."""
        self.predictor = predictor
        self.idle_timeout = idle_timeout
        self._last_submit_t = time.monotonic()
        self.detector = detector or REALTIME_DETECTOR
        self._params = {**DEFAULT_PARAMS, **params}
        self._lock = threading.Lock()          # chỉ bảo vệ việc đổi chỗ tham chiếu, không bao giờ giữ lúc tính toán
        self._pending = None                   # (frame, t) mới nhất đang chờ
        self._snapshot = Snapshot((), (0, 0, 3), {"n_faces": 0, "worker_fps": 0.0, "frames_dropped": 0,
                                                  "timestamp": time.monotonic(), "error": None})
        self._stop = threading.Event()
        self._thread = None
        self._dropped = 0
        self._tracker = Tracker(self._params)
        self.detect_ms_hist = deque(maxlen=5000)
        self.embed_ms_hist = deque(maxlen=5000)
        self.cycle_times = deque(maxlen=30)
        self._predict_errors = 0               # số lần liên tiếp predictor báo lỗi (độ tin cậy None)
        self._embedder = None                  # luồng phụ chạy predictor, tạo ở start()
        self._embedding = None                 # Future của lô đang embed, None = đang rảnh
        self._embed_ms = 0.0                   # thời gian embed + phân loại của lô gần nhất

    # ----- luồng video -----
    def submit(self, frame_bgr):
        """Gọi từ luồng video, không chặn. Chỉ giữ frame mới nhất (frame chờ cũ bị ghi đè). Sao chép frame vì bên gọi có
        thể vẽ lên frame ngay sau đó."""
        item = (frame_bgr.copy(), time.monotonic())
        with self._lock:
            if self._pending is not None:
                self._dropped += 1
            self._pending = item
            self._last_submit_t = time.monotonic()

    def latest(self):
        return self._snapshot                  # đọc một tham chiếu tới đối tượng bất biến

    def update_params(self, **params):
        unknown = set(params) - set(DEFAULT_PARAMS)
        if unknown:
            raise KeyError(f"Tham số không có: {sorted(unknown)}")
        with self._lock:
            self._params = {**self._params, **params}

    # ----- vòng đời -----
    def start(self):
        """Nạp model (detector, ArcFace, predictor) ngay tại đây để lần chậm đầu tiên không rơi vào lúc đang xem video."""
        if self._thread is not None:
            return self
        from face_pipeline import detect_faces, embed_face
        rng = np.random.default_rng(0)
        warm = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
        detect_faces(warm, backend=self.detector)
        embed_face(rng.integers(0, 255, (112, 112, 3), dtype=np.uint8), BENCH_EMBEDDING)
        self.predictor(rng.integers(0, 255, (112, 112, 3), dtype=np.uint8))
        self._stop.clear()
        self._last_submit_t = time.monotonic()
        self._embedder = ThreadPoolExecutor(max_workers=1, thread_name_prefix="realtime-embed")
        self._embedding = None
        self._thread = threading.Thread(target=self._run, name="realtime-worker", daemon=True)
        self._thread.start()
        return self

    def stop(self, timeout=10.0):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)
            if self._thread.is_alive():
                print("Cảnh báo: worker chưa dừng sau", timeout, "giây")
            self._thread = None
        if self._embedder is not None:
            self._embedder.shutdown(wait=False, cancel_futures=True)
            self._embedder = None

    @property
    def running(self):
        return self._thread is not None and self._thread.is_alive()

    # ----- worker -----
    def _take(self):
        with self._lock:
            item, self._pending = self._pending, None
            params = self._params
        return item, params

    def _run(self):
        errors = 0
        while not self._stop.is_set():
            item, params = self._take()
            if item is None:
                if self.idle_timeout and time.monotonic() - self._last_submit_t > self.idle_timeout:
                    return
                time.sleep(0.005)
                continue
            try:
                self._process(item, params)
                errors = 0
            except Exception as e:             # không để thread chết vì một frame lỗi
                errors += 1
                print(f"[realtime] lỗi ({errors}/{MAX_CONSECUTIVE_ERRORS}): {type(e).__name__}: {e}")
                if errors >= MAX_CONSECUTIVE_ERRORS:
                    stats = dict(self._snapshot.stats, error=f"{type(e).__name__}: {e}")
                    self._snapshot = Snapshot(self._snapshot.results, self._snapshot.frame_shape, stats, self._snapshot.frame_t)
                    return

    def _predict_batch(self, jobs):
        """Chạy ở luồng phụ. jobs: list (track, face_bgr). Không đụng vào tracker, chỉ trả kết quả về."""
        out = []
        for track, face_bgr in jobs:
            t0 = time.perf_counter()
            try:
                name, confidence = self.predictor(face_bgr)
            except Exception as e:
                print(f"[realtime] lỗi phân loại: {type(e).__name__}: {e}")
                name, confidence = "Unknown", None
            out.append((track, name, confidence, (time.perf_counter() - t0) * 1000))
        return out

    def _collect_predictions(self):
        """Ghi phiếu của lô đã xong (ở luồng worker, nên tracker chỉ có một luồng sửa)."""
        if self._embedding is None or not self._embedding.done():
            return
        results, self._embedding = self._embedding.result(), None
        self._embed_ms = sum(ms for *_, ms in results)
        for track, name, confidence, ms in results:
            self.embed_ms_hist.append(ms)
            if confidence is None:
                # predict_name_with_algo trả ("Unknown", None) khi gặp lỗi: không bỏ phiếu, kẻo gán "Unknown" giả cho người quen
                self._predict_errors += 1
                continue
            self._predict_errors = 0
            self._tracker.record(track, name, confidence, time.monotonic())

    def _process(self, item, params):
        from face_pipeline import detect_faces
        from recognition import FaceResult

        frame, frame_t = item
        t_cycle = time.monotonic()
        h, w = frame.shape[:2]
        scale = min(1.0, params["detect_width"] / w)
        small = cv2.resize(frame, (int(round(w * scale)), int(round(h * scale)))) if scale < 1 else frame

        t0 = time.perf_counter()
        faces = detect_faces(small, backend=self.detector)
        detect_ms = (time.perf_counter() - t0) * 1000
        self.detect_ms_hist.append(detect_ms)

        detections = []
        for f in faces:
            fa = f["facial_area"]
            box = (fa["x"] / scale, fa["y"] / scale, fa["w"] / scale, fa["h"] / scale)
            if min(box[2], box[3]) < params["min_face"]:
                continue
            detections.append({"box": box, "conf": f["confidence"], "face_bgr": f["face_bgr"]})

        self._tracker.p = params
        self._collect_predictions()      # trước update(): track vừa có phiếu thì không bị chọn embed lại ngay
        now = time.monotonic()
        active, to_embed = self._tracker.update(detections, now)

        if to_embed and self._embedding is None:
            jobs = [(track, det["face_bgr"]) for track, det in to_embed]
            self._embedding = self._embedder.submit(self._predict_batch, jobs)

        results = tuple(
            FaceResult(box=tuple(int(round(v)) for v in t.box), name=t.label(params["min_votes"]),
                       confidence=t.confidence, detect_conf=t.detect_conf, track_id=t.id)
            for t in active
        )
        end = time.monotonic()
        self.cycle_times.append(end)
        fps = (len(self.cycle_times) - 1) / (self.cycle_times[-1] - self.cycle_times[0]) if len(self.cycle_times) > 1 else 0.0
        with self._lock:
            dropped = self._dropped
        stats = {"worker_fps": fps, "detect_ms": detect_ms, "embed_ms": self._embed_ms, "n_faces": len(results),
                 "frames_dropped": dropped, "predict_errors": self._predict_errors, "timestamp": end, "cycle_ms": (end - t_cycle) * 1000, "error": None}
        self._snapshot = Snapshot(results, frame.shape, stats, frame_t)


# =========================
# TỰ KIỂM TRA TRACKER
# =========================
def _selftest():
    results = []

    def check(name, ok, detail=""):
        results.append(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))

    def det(box):
        return {"box": box, "conf": 0.9, "face_bgr": np.zeros((8, 8, 3), np.uint8)}

    p = dict(DEFAULT_PARAMS)

    # 1. một khung đứng yên (kèm rung 1 px) giữ cùng id
    tr, ids = Tracker(p), set()
    for i in range(12):
        active, _ = tr.update([det((100 + i % 2, 100, 120, 120))], i * 0.1)
        ids |= {t.id for t in active}
    check("khung đứng yên giữ cùng id", ids == {1} and len(tr.tracks) == 1, f"ids={sorted(ids)}")

    # 2. khung di chuyển chậm (6 px mỗi 0,1 s) giữ id
    tr, ids = Tracker(p), set()
    for i in range(30):
        active, _ = tr.update([det((50 + 6 * i, 100, 120, 120))], i * 0.1)
        ids |= {t.id for t in active}
    check("khung di chuyển chậm giữ id", ids == {1}, f"ids={sorted(ids)}")

    # 3. hai khung gần nhau (cách 20 px, không chồng nhau) tiến lại gần rồi tách: không đổi id chéo
    tr = Tracker(p)
    left_id = right_id = None
    swapped = False
    for i in range(20):
        dx = 12 * i if i < 10 else 12 * (20 - i)       # tiến lại gần rồi lùi ra
        a, b = (100 + dx, 100, 100, 100), (320 - dx, 100, 100, 100)
        active, _ = tr.update([det(a), det(b)], i * 0.1)
        by_x = sorted(active, key=lambda t: t.box[0])
        if i == 0:
            left_id, right_id = by_x[0].id, by_x[1].id
        elif i < 10:                                    # chưa chồng nhau: trái vẫn là trái
            swapped |= by_x[0].id != left_id or by_x[1].id != right_id
    check("hai khung gần nhau không đổi id chéo", not swapped and left_id != right_id and len(tr.tracks) == 2,
          f"trái={left_id} phải={right_id}")

    # 4. khung biến mất quá max_age_s rồi xuất hiện lại: id mới
    tr = Tracker(p)
    tr.update([det((100, 100, 120, 120))], 0.0)
    tr.update([det((100, 100, 120, 120))], 0.5)
    tr.update([], 1.0)                                  # chưa quá max_age_s (1,0 s kể từ lần thấy cuối 0,5)
    kept = len(tr.tracks) == 1
    tr.update([], 1.8)                                  # quá max_age_s: xoá
    gone = len(tr.tracks) == 0
    active, _ = tr.update([det((100, 100, 120, 120))], 2.0)
    check("biến mất quá max_age_s rồi xuất hiện lại: id mới", kept and gone and active[0].id == 2,
          f"giữ={kept} xoá={gone} id_mới={active[0].id}")

    # 5. bỏ phiếu và lên lịch embed
    tr = Tracker(p)
    active, to_embed = tr.update([det((100, 100, 120, 120))], 0.0)
    ok1 = len(to_embed) == 1 and active[0].label(p["min_votes"]) == ""
    tr.record(active[0], "A", 1.0, 0.1)
    active, to_embed = tr.update([det((100, 100, 120, 120))], 0.2)
    ok2 = len(to_embed) == 1 and active[0].label(p["min_votes"]) == ""     # 1 phiếu: chưa đủ, vẫn cần embed
    tr.record(active[0], "A", 1.0, 0.3)
    active, to_embed = tr.update([det((100, 100, 120, 120))], 0.4)
    ok3 = not to_embed and active[0].label(p["min_votes"]) == "A"           # đủ 2 phiếu: có nhãn, chưa đến hạn làm mới
    active, to_embed = tr.update([det((100, 100, 120, 120))], 2.0)
    ok4 = len(to_embed) == 1                                                  # quá RT_EMBED_EVERY_S
    check("bỏ phiếu và lịch embed", ok1 and ok2 and ok3 and ok4, f"{ok1} {ok2} {ok3} {ok4}")

    # 6. giới hạn số lần embed mỗi vòng
    tr = Tracker(dict(p, max_embeds_per_cycle=1))
    _, to_embed = tr.update([det((0, 0, 100, 100)), det((200, 0, 100, 100)), det((400, 0, 100, 100))], 0.0)
    check("tối đa max_embeds_per_cycle mặt mỗi vòng", len(to_embed) == 1, f"{len(to_embed)} mặt")

    print("\nTất cả PASS" if all(results) else "\nCó FAIL")
    return 0 if all(results) else 1


if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv:
        sys.exit(_selftest())
    print("Dùng: python -m realtime --selftest")
