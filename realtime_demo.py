"""Chạy lõi realtime OFFLINE trên video hoặc video tổng hợp có đáp án (docs/realtime/PHASE_2_LOI_REALTIME.md bước 2.5).

    python realtime_demo.py --images dataset --faces 3 --seconds 30 --algo SVM-linear --out results/realtime/demo_3faces.mp4
    python realtime_demo.py --video duong_dan/video.mp4 --algo KNN

--images DIR --faces N: video tổng hợp 640x480 phát ~25 khung/giây thật (time.sleep). N "chỗ", mỗi chỗ hiện ảnh của một
  người (chọn ngẫu nhiên với hạt giống cố định, chỉ người có trong model), trượt chậm qua lại, rồi biến mất và được thay
  bằng người khác (người ra vào). Nhãn đúng là tên thư mục. Cần thư mục DIR/<người>/<ảnh>. Nên dùng ảnh CHƯA TỪNG train
  (external/pins_demo_test); nếu dùng dataset/ thì model đã thấy các ảnh đó và label_accuracy cao giả.
--video FILE: đọc bằng cv2.VideoCapture (file trên đĩa). Không có đáp án nên chỉ báo FPS, độ trễ, nhấp nháy.

Mỗi khung: recognizer.submit(frame) rồi draw_results(frame, latest().results). Số liệu ghi ra results/realtime/demo_<tên>.csv.
Ghép khung với đáp án: tâm khung kết quả nằm trong hình chữ nhật của ảnh đáp án.
"""
import argparse
import math
import os
import random
import statistics
import threading
import time

import numpy as np

# config phải được import trước deepface
from config import BENCH_EMBEDDING, CLASSIFIER_NAMES, DEMO_ALGORITHMS, PROJECT_ROOT, REALTIME_DETECTOR, RESULTS_DIR
import classifiers
import cv2
from face_pipeline import imread_unicode
from realtime import DEFAULT_PARAMS, RealtimeRecognizer
from recognition import draw_results, make_algo_predictor

FRAME_W, FRAME_H = 640, 480
IMAGE_EXTS = (".jpg", ".jpeg", ".png")


# =========================
# NGUỒN: VIDEO TỔNG HỢP CÓ ĐÁP ÁN
# =========================
class SyntheticSource:
    def __init__(self, images_dir, n_faces, people, hold=8.0, gap=1.5, seed=0):
        self.dir, self.n, self.hold, self.gap = images_dir, n_faces, hold, gap
        self.people = sorted(people)
        self.rng = random.Random(seed)
        self.height = {1: 300, 2: 260, 3: 220}.get(n_faces, 200)
        self.slots = [{"person": None, "img": None, "on": 0.0, "off": 0.0, "appear": 0} for _ in range(n_faces)]
        for s in range(n_faces):
            self._assign(s, s * 1.0)         # các chỗ lệch nhau 1 giây lúc bắt đầu
        y = np.linspace(105, 150, FRAME_H, dtype=np.uint8)[:, None, None]
        self.bg = np.broadcast_to(y, (FRAME_H, FRAME_W, 3)).copy()

    def _assign(self, s, t_on):
        slot = self.slots[s]
        taken = {o["person"] for i, o in enumerate(self.slots) if i != s}
        person = self.rng.choice([p for p in self.people if p not in taken])
        folder = os.path.join(self.dir, person)
        files = sorted(f for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXTS))
        img = imread_unicode(os.path.join(folder, self.rng.choice(files)))
        band = FRAME_W / self.n
        scale = min(self.height / img.shape[0], (band - 30) / img.shape[1])
        slot.update(person=person, img=cv2.resize(img, (max(1, int(img.shape[1] * scale)), max(1, int(img.shape[0] * scale)))),
                    on=t_on, off=t_on + self.hold, appear=slot["appear"] + 1)

    def frame_at(self, t):
        frame = self.bg.copy()
        truth = []
        band = FRAME_W / self.n
        for s, slot in enumerate(self.slots):
            if t >= slot["off"] + self.gap:
                self._assign(s, slot["off"] + self.gap)
            if not (slot["on"] <= t < slot["off"]):
                continue
            ih, iw = slot["img"].shape[:2]
            x = int(s * band + (band - iw) / 2 + 12 * math.sin(2 * math.pi * t / 6 + s))
            y = int((FRAME_H - ih) / 2 + 10 * math.sin(2 * math.pi * t / 5 + 2 * s))
            frame[y:y + ih, x:x + iw] = slot["img"]
            truth.append({"key": (s, slot["appear"]), "person": slot["person"], "rect": (x, y, iw, ih)})
        return frame, truth


class VideoSource:
    def __init__(self, path):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise SystemExit(f"Không mở được video {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0

    def frame_at(self, t):
        ok, frame = self.cap.read()
        return (frame if ok else None), []


# =========================
# CHẠY VÀ ĐO
# =========================
def inside(rect, box):
    cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
    return rect[0] <= cx <= rect[0] + rect[2] and rect[1] <= cy <= rect[1] + rect[3]


def pct(values, q):
    return float(np.percentile(values, q)) if values else float("nan")


def run(args):
    model, meta = classifiers.load(classifiers.model_file(args.algo, BENCH_EMBEDDING))
    params = {}
    for item in args.param or []:
        key, value = item.split("=")
        params[key] = type(DEFAULT_PARAMS[key])(float(value))
    rec = RealtimeRecognizer(make_algo_predictor(model, meta), detector=args.detector, **params)
    print(f"Nạp model và khởi động worker ({args.algo}, detector {args.detector})...")
    rec.start()

    if args.video:
        source, fps = VideoSource(args.video), None
        fps = source.fps
    else:
        known = {str(c) for c in model.classes_}
        people = [p for p in os.listdir(args.images) if p in known and os.path.isdir(os.path.join(args.images, p))]
        if len(people) < args.faces + 1:
            raise SystemExit(f"Chỉ có {len(people)} người của model trong {args.images}")
        source, fps = SyntheticSource(args.images, args.faces, people, hold=args.hold, seed=args.seed), args.fps
        print(f"Video tổng hợp: {args.faces} mặt, {len(people)} người có trong model, ảnh từ {args.images}")

    writer = None
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (FRAME_W, FRAME_H))

    appeared, first_label, ids_of = {}, {}, {}
    label_of, flicker, track_ids = {}, 0, set()
    n_correct = n_labeled = n_unmatched = n_wrong_unknown = 0
    lags, n_frames = [], 0
    t_start = time.monotonic()
    k = 0
    while True:
        target = t_start + k / fps
        now = time.monotonic()
        if target > now:
            time.sleep(target - now)
        t = time.monotonic() - t_start
        if t >= args.seconds:
            break
        frame, truth = source.frame_at(t)
        if frame is None:
            break
        if frame.shape[:2] != (FRAME_H, FRAME_W):
            frame = cv2.resize(frame, (FRAME_W, FRAME_H))

        rec.submit(frame)
        snap = rec.latest()
        lags.append((time.monotonic() - snap.frame_t) * 1000 if snap.frame_t else float("nan"))

        for g in truth:
            appeared.setdefault(g["key"], t)
        for r in snap.results:
            track_ids.add(r.track_id)
            if r.name:
                if label_of.get(r.track_id) not in (None, r.name):
                    flicker += 1
                label_of[r.track_id] = r.name
            g = next((g for g in truth if inside(g["rect"], r.box)), None)
            if g is None:
                n_unmatched += 1
                continue
            ids_of.setdefault(g["key"], set()).add(r.track_id)
            if r.name:
                n_labeled += 1
                n_correct += r.name == g["person"]
                n_wrong_unknown += r.name == "Unknown"
                first_label.setdefault(g["key"], t)

        draw_results(frame, snap.results)
        if writer:
            writer.write(frame)
        if args.show:
            cv2.imshow("realtime_demo", frame)
            if cv2.waitKey(1) == 27:
                break
        n_frames += 1
        k = max(k + 1, int((time.monotonic() - t_start) * fps))   # webcam thật không phát bù khung đã lỡ

    elapsed = time.monotonic() - t_start
    stats = rec.latest().stats
    detect, embed = list(rec.detect_ms_hist), list(rec.embed_ms_hist)
    cycles = len(rec.cycle_times)
    rec.stop()
    if writer:
        writer.release()
    leaked = [th.name for th in threading.enumerate() if th.name == "realtime-worker"]

    ttl = [first_label[key] - appeared[key] for key in first_label]
    row = {
        "algo": args.algo, "n_faces": args.faces if not args.video else "", "seconds": round(elapsed, 1),
        "display_fps": round(n_frames / elapsed, 1), "worker_fps": round(stats["worker_fps"], 2),
        "detect_ms_median": round(pct(detect, 50), 1), "detect_ms_p95": round(pct(detect, 95), 1),
        "embed_ms_median": round(pct(embed, 50), 1),
        "time_to_label_s_median": round(pct(ttl, 50), 2), "time_to_label_s_p95": round(pct(ttl, 95), 2),
        "label_accuracy": round(n_correct / n_labeled, 4) if n_labeled else "",
        "flicker_per_min": round(flicker / (elapsed / 60), 2), "flicker_per_track": round(flicker / max(len(track_ids), 1), 2),
        "id_switches": sum(len(v) - 1 for v in ids_of.values()) if not args.video else "",
        "appearances": len(appeared), "unlabeled_appearances": len(appeared) - len(first_label),
        "wrong_unknown_frames": n_wrong_unknown, "labeled_face_frames": n_labeled, "unmatched_result_frames": n_unmatched,
        "result_lag_ms_median": round(float(np.nanmedian(lags)), 0) if lags else "",
        "frames_dropped": stats["frames_dropped"], "worker_cycles": cycles, "worker_thread_leaked": bool(leaked),
        "error": stats.get("error") or "",
    }
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--images", help="thư mục DIR/<người>/<ảnh> cho video tổng hợp")
    src.add_argument("--video", help="file video")
    parser.add_argument("--faces", type=int, default=1, choices=[1, 2, 3])
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--algo", default=DEMO_ALGORITHMS[0], choices=CLASSIFIER_NAMES)
    parser.add_argument("--detector", default=REALTIME_DETECTOR)
    parser.add_argument("--fps", type=float, default=25.0, help="tốc độ phát của video tổng hợp")
    parser.add_argument("--hold", type=float, default=8.0, help="mỗi người hiện bao nhiêu giây trước khi ra")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--param", nargs="*", help="đổi tham số realtime, ví dụ embed_every_s=1.0 min_votes=2")
    parser.add_argument("--out", help="ghi video đã vẽ (mp4)")
    parser.add_argument("--name", help="tên file kết quả: results/realtime/demo_<tên>.csv")
    parser.add_argument("--show", action="store_true", help="hiện cửa sổ (cần màn hình)")
    args = parser.parse_args()

    if args.images and os.path.basename(os.path.normpath(args.images)) == "dataset":
        print("Cảnh báo: ảnh lấy từ dataset/ mà model đã train, nên label_accuracy cao giả (chỉ so sánh tương đối).")
    row = run(args)

    name = args.name or f"{args.algo}_{'video' if args.video else str(args.faces) + 'faces'}"
    out = os.path.join(RESULTS_DIR, "realtime", f"demo_{name}.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    import pandas as pd
    pd.DataFrame([row]).to_csv(out, index=False)
    print()
    for key, value in row.items():
        print(f"  {key:<26} {value}")
    print(f"\nĐã ghi {out}")


if __name__ == "__main__":
    main()
