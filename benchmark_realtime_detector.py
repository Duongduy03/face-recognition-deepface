"""Chọn detector nhanh cho nhận diện realtime (docs/realtime/PHASE_1_DETECTOR.md).

    python benchmark_realtime_detector.py                      # tốc độ + độ chính xác + so sánh crop
    python benchmark_realtime_detector.py --skip-accuracy      # bỏ phần B (khi chưa có external/pins_demo_test/)
    python benchmark_realtime_detector.py --detectors yunet retinaface --runs 10

A. Tốc độ (detector_speed.csv): khung 640x480 giả lập webcam có 1, 2, 3 mặt.
B. Độ chính xác (detector_compare.csv): ảnh CHƯA TỪNG train (external/pins_demo_test/), qua từng detector rồi model đã train.
   Không có thư mục đó thì phần này bị bỏ qua (không đo trên dataset/: model đã thấy các ảnh đó, số sẽ cao giả).
C. So sánh crop (crop_similarity.csv, crops_compare.jpg): cùng một ảnh, embedding của crop RetinaFace so với crop của từng
   detector bằng cosine. Không cần nhãn nên chạy được trên ảnh của dataset/.

Chỉ ghi vào results/realtime/. Không sửa model, không ghi vào output/ hay dataset/.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

# config phải được import trước deepface (stdout UTF-8)
from config import BENCH_EMBEDDING, DEMO_ALGORITHMS, PROJECT_ROOT, RESULTS_DIR
import classifiers
import cv2
from deepface import DeepFace
from face_pipeline import detect_faces, embed_face, imread_unicode, largest_face, load_bench_subset

DEFAULT_DETECTORS = ["yunet", "opencv", "ssd", "fastmtcnn", "centerface", "retinaface"]
REFERENCE = "retinaface"
TEST_DIR = os.path.join(PROJECT_ROOT, "external", "pins_demo_test")
IMAGE_EXTS = (".jpg", ".jpeg", ".png")
FRAME_W, FRAME_H = 640, 480
FRAME_KINDS = {"1 mat": 1, "2 mat": 2, "3 mat": 3}


# =========================
# KHUNG HÌNH GIẢ LẬP
# =========================
def make_frame(images):
    """Khung 640x480 nền xám: 1 ảnh giữ tỉ lệ đặt giữa; 2 hoặc 3 ảnh xếp ngang, cao 360 px (thu nhỏ nếu quá rộng)."""
    canvas = np.full((FRAME_H, FRAME_W, 3), 128, dtype=np.uint8)
    h = FRAME_H if len(images) == 1 else 360
    tiles = []
    for img in images:
        scale = h / img.shape[0]
        tiles.append(cv2.resize(img, (max(1, int(img.shape[1] * scale)), h)))
    row = np.hstack(tiles)
    if row.shape[1] > FRAME_W:
        row = cv2.resize(row, (FRAME_W, max(1, int(row.shape[0] * FRAME_W / row.shape[1]))))
    y0, x0 = (FRAME_H - row.shape[0]) // 2, (FRAME_W - row.shape[1]) // 2
    canvas[y0:y0 + row.shape[0], x0:x0 + row.shape[1]] = row
    return canvas


def list_images(root):
    """Mọi ảnh trong root/<người>/..., sắp xếp theo (người, tên file): thứ tự cố định để chạy lại ra cùng kết quả."""
    rows = []
    for person in sorted(os.listdir(root)):
        folder = os.path.join(root, person)
        if os.path.isdir(folder):
            rows += [(person, os.path.join(folder, f)) for f in sorted(os.listdir(folder)) if f.lower().endswith(IMAGE_EXTS)]
    return rows


def spread(items, n):
    """n phần tử rải đều trong items (cố định, không ngẫu nhiên)."""
    if len(items) <= n:
        return list(items)
    return [items[int(i * len(items) / n)] for i in range(n)]


def build_detector(name):
    """None nếu build được, ngược lại là thông báo lỗi ngắn."""
    try:
        DeepFace.build_model(task="face_detector", model_name=name)
        return None
    except Exception as e:   # thiếu trọng số, thiếu thư viện...
        return f"{type(e).__name__}: {str(e)[:150]}"


# =========================
# PHẦN A: TỐC ĐỘ
# =========================
def run_speed(detectors, sources, runs, out_dir):
    n_distinct = 5   # vài khung khác nhau mỗi loại, đo xoay vòng
    frames = {}
    for kind, k in FRAME_KINDS.items():
        frames[kind] = [make_frame([imread_unicode(sources[(j * k + i) % len(sources)]) for i in range(k)])
                        for j in range(n_distinct)]

    rows = []
    for det in detectors:
        err = build_detector(det)
        if err:
            print(f"[{det}] unavailable: {err}")
            rows += [{"detector": det, "frame_kind": kind, "n_runs": 0, "median_ms": np.nan, "p95_ms": np.nan,
                      "mean_faces": np.nan, "status": f"unavailable: {err}"} for kind in FRAME_KINDS]
            continue
        detect_faces(frames["1 mat"][0], backend=det)   # chạy thử để nạp model, không tính giờ
        for kind in FRAME_KINDS:
            times, counts = [], []
            for r in range(runs):
                t0 = time.perf_counter()
                faces = detect_faces(frames[kind][r % n_distinct], backend=det)
                times.append((time.perf_counter() - t0) * 1000)
                counts.append(len(faces))
            rows.append({"detector": det, "frame_kind": kind, "n_runs": runs, "median_ms": round(float(np.median(times)), 1),
                         "p95_ms": round(float(np.percentile(times, 95)), 1), "mean_faces": round(float(np.mean(counts)), 2),
                         "status": "ok"})
            print(f"[{det}] {kind}: trung vi {rows[-1]['median_ms']} ms, p95 {rows[-1]['p95_ms']} ms, "
                  f"mat tim thay TB {rows[-1]['mean_faces']}")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "detector_speed.csv"), index=False)
    return df


# =========================
# PHẦN B: ĐỘ CHÍNH XÁC
# =========================
def predict(model, meta, embedding):
    """Giống app.predict_name_with_algo: nhãn, hoặc Unknown nếu độ tin cậy dưới ngưỡng."""
    x = embedding[None, :]
    pred = str(model.predict(x)[0])
    conf = float(classifiers.scores(model, x)[0].max())
    thr = meta.get("threshold")
    return ("Unknown" if thr is not None and conf < thr else pred), conf


def run_accuracy(detectors, algos, per_person, out_dir):
    if not os.path.isdir(TEST_DIR):
        print(f"\nBo qua phan B: chua co {TEST_DIR} (anh chua tung train; xem docs/realtime/PHASE_1_DETECTOR.md muc 4).")
        return None
    loaded = {a: classifiers.load(classifiers.model_file(a, BENCH_EMBEDDING)) for a in algos}
    known = set(str(c) for c in next(iter(loaded.values()))[0].classes_)
    by_person = {}
    for person, path in list_images(TEST_DIR):
        by_person.setdefault(person, []).append(path)
    skipped = [p for p in by_person if p not in known]
    images = [(p, f) for p in sorted(by_person) if p in known for f in by_person[p][:per_person]]
    print(f"\nPhan B: {len(images)} anh, {len(by_person) - len(skipped)} nguoi (bo {len(skipped)} nguoi khong co trong model)")

    rows = []
    for det in detectors:
        if build_detector(det):
            continue
        stat = {a: {"correct": 0, "detected": 0, "unknown": 0} for a in algos}
        det_ms = []
        for n, (person, path) in enumerate(images, 1):
            img = imread_unicode(path)
            t0 = time.perf_counter()
            faces = detect_faces(img, backend=det)
            det_ms.append((time.perf_counter() - t0) * 1000)
            if not faces:
                continue
            emb = embed_face(largest_face(faces)["face_bgr"], BENCH_EMBEDDING)
            for a in algos:
                name, _ = predict(*loaded[a], emb)
                stat[a]["detected"] += 1
                stat[a]["correct"] += name == person
                stat[a]["unknown"] += name == "Unknown"
            if n % 100 == 0:
                print(f"  [{det}] {n}/{len(images)}")
        for a in algos:
            s, nd = stat[a], max(stat[a]["detected"], 1)
            rows.append({"detector": det, "algo": a, "n_images": len(images),
                         "detect_rate": round(stat[a]["detected"] / len(images), 4),
                         "top1_acc_detected": round(s["correct"] / nd, 4),
                         "top1_acc_all": round(s["correct"] / len(images), 4),
                         "unknown_rate": round(s["unknown"] / nd, 4),
                         "median_detect_ms": round(float(np.median(det_ms)), 1)})
    df = pd.DataFrame(rows)
    ref = df[df["detector"] == REFERENCE].set_index("algo")["top1_acc_all"]
    df["delta_vs_retinaface"] = [round((r.top1_acc_all - ref[r.algo]) * 100, 2) if r.algo in ref.index else np.nan
                                 for r in df.itertuples()]
    df.to_csv(os.path.join(out_dir, "detector_compare.csv"), index=False)
    return df


# =========================
# PHẦN C: SO SÁNH CROP
# =========================
def run_crops(detectors, sources, out_dir, n_tile=12):
    cache = {}   # (detector, path) -> mặt lớn nhất hoặc None

    def face_of(det, path, img):
        if (det, path) not in cache:
            faces = detect_faces(img, backend=det)
            cache[(det, path)] = largest_face(faces) if faces else None
        return cache[(det, path)]

    dets = [d for d in detectors if d != REFERENCE and not build_detector(d)]
    cos = {d: [] for d in dets}
    found = {d: 0 for d in dets}
    shapes = {d: [] for d in dets}
    ref_shapes, tiles = [], []
    for n, path in enumerate(sources, 1):
        img = imread_unicode(path)
        ref = face_of(REFERENCE, path, img)
        if ref is None:
            continue
        ref_emb = embed_face(ref["face_bgr"], BENCH_EMBEDDING)
        ref_shapes.append(ref["face_bgr"].shape[:2])
        row = [ref["face_bgr"]]
        for d in dets:
            f = face_of(d, path, img)
            if f is None:
                row.append(None)
                continue
            found[d] += 1
            shapes[d].append(f["face_bgr"].shape[:2])
            cos[d].append(float(np.dot(ref_emb, embed_face(f["face_bgr"], BENCH_EMBEDDING))))
            row.append(f["face_bgr"])
        if len(tiles) < n_tile and n % max(1, len(sources) // n_tile) == 0:
            tiles.append(row)
        if n % 25 == 0:
            print(f"  crop {n}/{len(sources)}")

    n_ref = len(ref_shapes)
    rows = []
    for d in dets:
        c = np.array(cos[d]) if cos[d] else np.array([np.nan])
        rows.append({"detector": d, "n_images": len(sources), "n_ref_found": n_ref,
                     "detect_rate_on_ref_found": round(found[d] / max(n_ref, 1), 4),
                     "cosine_median": round(float(np.nanmedian(c)), 4), "cosine_p5": round(float(np.nanpercentile(c, 5)), 4),
                     "cosine_mean": round(float(np.nanmean(c)), 4),
                     "crop_shape_median": "x".join(str(int(v)) for v in np.median(shapes[d], axis=0)) if shapes[d] else ""})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "crop_similarity.csv"), index=False)
    print("Crop RetinaFace (shape trung vi):", "x".join(str(int(v)) for v in np.median(ref_shapes, axis=0)) if ref_shapes else "?")

    # ảnh ghép: mỗi hàng một ảnh gốc, cột 0 = RetinaFace, các cột sau = từng detector (ô đen = không tìm thấy mặt)
    size = 112
    sheet = []
    header = np.zeros((22, size * (len(dets) + 1), 3), dtype=np.uint8)
    for i, label in enumerate([REFERENCE] + dets):
        cv2.putText(header, label, (i * size + 4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    sheet.append(header)
    for row in tiles:
        sheet.append(np.hstack([cv2.resize(t, (size, size)) if t is not None else np.zeros((size, size, 3), np.uint8)
                                for t in row]))
    cv2.imencode(".jpg", np.vstack(sheet))[1].tofile(os.path.join(out_dir, "crops_compare.jpg"))
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--detectors", nargs="+", default=DEFAULT_DETECTORS)
    parser.add_argument("--algos", nargs="+", default=list(DEMO_ALGORITHMS))
    parser.add_argument("--per-person", type=int, default=3, help="phần B: số ảnh test mỗi người")
    parser.add_argument("--runs", type=int, default=30, help="phần A: số lần đo mỗi loại khung")
    parser.add_argument("--crop-images", type=int, default=100, help="phần C: số ảnh")
    parser.add_argument("--out", default=os.path.join(RESULTS_DIR, "realtime"))
    parser.add_argument("--skip-speed", action="store_true")
    parser.add_argument("--skip-accuracy", action="store_true")
    parser.add_argument("--no-crops", action="store_true", help="bỏ phần C")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # ảnh nguồn cho phần A và C: ảnh test nếu có, không thì ảnh gốc của tập con benchmark trong dataset/
    if os.path.isdir(TEST_DIR):
        sources = [p for _, p in list_images(TEST_DIR)]
        print(f"Nguon anh cho phan A, C: {TEST_DIR}")
    else:
        sources = list(load_bench_subset()["src_path"])
        print(f"Chua co {TEST_DIR}: phan A, C dung anh trong dataset/ (tap con benchmark, {len(sources)} anh)")

    if not args.skip_speed:
        print("\n=== A. Toc do ===")
        df = run_speed(args.detectors, spread(sources, 30), args.runs, args.out)
        print(df.pivot(index="detector", columns="frame_kind", values="median_ms").to_string())
    if not args.skip_accuracy:
        print("\n=== B. Do chinh xac ===")
        df = run_accuracy(args.detectors, args.algos, args.per_person, args.out)
        if df is not None:
            print(df.to_string(index=False))
    if not args.no_crops:
        print("\n=== C. So sanh crop ===")
        df = run_crops(args.detectors, spread(sources, args.crop_images), args.out)
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
