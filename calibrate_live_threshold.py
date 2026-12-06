"""Đo và đề xuất ngưỡng Unknown cho pipeline realtime (docs/realtime/PHASE_4_TINH_CHINH.md bước 2).

    python calibrate_live_threshold.py                 # SVM-linear và KNN
    python calibrate_live_threshold.py --algos KNN --strangers 200

Vấn đề: ngưỡng trong model đã train được tính trên crop RetinaFace của dataset; realtime dùng detector khác. Ở đây ảnh đi qua
ĐÚNG pipeline realtime (detect bằng config.REALTIME_DETECTOR trên ảnh gốc, lấy mặt lớn nhất, embed ArcFace, classifier).

Dữ liệu: kế hoạch gốc dùng external/pins_demo_test/ (ảnh chưa từng train). Nếu thư mục đó không có, script dùng PHƯƠNG ÁN THAY THẾ:
  * "người quen": chia 80/20 tập con benchmark (cùng cách chia như benchmark.py), train mô hình tạm trên 80% (embedding RetinaFace
    đã cache) rồi chạy 20% còn lại (ảnh gốc, chưa từng train) qua pipeline realtime. Mô hình tạm giống mô hình thật nhưng ít dữ liệu
    hơn, nên ngưỡng đo được chỉ gần đúng với model đầy đủ (model đầy đủ có thêm 25% mẫu).
  * "người lạ": mỗi người một ảnh, lấy từ những người trong dataset/ KHÔNG nằm trong tập con (model chưa biết họ).
Không ghi đè model đã train. Ghi results/realtime/live_threshold.csv và live_threshold_sweep.csv; cache embedding ở
output/live_calib_cache.npz (git bỏ qua) để chạy lại nhanh.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# config phải được import trước deepface
from config import BENCH_EMBEDDING, DATASET_DIR, IMAGE_EXTS, OUTPUT_DIR, REALTIME_DETECTOR, RESULTS_DIR, SEED, TEST_SIZE
import classifiers
import train_model
from face_pipeline import detect_faces, embed_dataset, embed_face, imread_unicode, largest_face, load_bench_subset

CACHE = os.path.join(OUTPUT_DIR, "live_calib_cache.npz")
QUANTILES = [0, 1, 2, 5, 10, 20]   # % mẫu người quen đoán đúng bị loại ở ngưỡng đề xuất


def realtime_embeddings(paths, label):
    """(X, found): embedding của mặt lớn nhất qua detector realtime; found[i] = False nếu không tìm thấy mặt (hàng đó là 0)."""
    cache = {}
    if os.path.exists(CACHE):
        with np.load(CACHE, allow_pickle=True) as d:
            if str(d["detector"]) == REALTIME_DETECTOR:
                cache = {p: (x, f) for p, x, f in zip(d["paths"], d["X"], d["found"])}
    todo = [p for p in paths if p not in cache]
    if todo:
        print(f"[{label}] detect ({REALTIME_DETECTOR}) + embed {len(todo)} ảnh ({len(cache)} đã có cache)...")
        t0 = time.perf_counter()
        for n, p in enumerate(todo, 1):
            img = imread_unicode(p)
            faces = detect_faces(img, backend=REALTIME_DETECTOR) if img is not None else []
            if faces:
                cache[p] = (embed_face(largest_face(faces)["face_bgr"], BENCH_EMBEDDING), True)
            else:
                cache[p] = (np.zeros(512, dtype="float32"), False)
            if n % 200 == 0:
                print(f"  {n}/{len(todo)} ({time.perf_counter() - t0:.0f}s)")
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        keys = list(cache)
        np.savez(CACHE, detector=REALTIME_DETECTOR, paths=np.array(keys), X=np.array([cache[k][0] for k in keys], dtype="float32"),
                 found=np.array([cache[k][1] for k in keys]))
    return np.array([cache[p][0] for p in paths], dtype="float32"), np.array([cache[p][1] for p in paths])


def stranger_paths(known, n):
    """Mỗi người một ảnh, từ những người trong dataset/ mà model không biết; rải đều, thứ tự cố định."""
    people = sorted(p for p in os.listdir(DATASET_DIR) if p not in known and os.path.isdir(os.path.join(DATASET_DIR, p)))
    picked = [people[int(i * len(people) / n)] for i in range(min(n, len(people)))]
    out = []
    for p in picked:
        files = sorted(f for f in os.listdir(os.path.join(DATASET_DIR, p)) if f.lower().endswith(IMAGE_EXTS))
        if files:
            out.append(os.path.join(DATASET_DIR, p, files[0]))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--algos", nargs="+", default=["SVM-linear", "KNN"])
    parser.add_argument("--strangers", type=int, default=300, help="số người lạ (mỗi người một ảnh)")
    parser.add_argument("--out", default=os.path.join(RESULTS_DIR, "realtime"))
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    pins_test = os.path.join(os.path.dirname(DATASET_DIR), "external", "pins_demo_test")
    if os.path.isdir(pins_test):
        print(f"Có {pins_test}, nhưng script này hiện chỉ cài phương án 80/20 (xem docstring).")
    df = load_bench_subset()
    X_all, _ = embed_dataset(BENCH_EMBEDDING, df, verbose=False)   # embedding RetinaFace đã cache, không detect
    y_all = df["person"].to_numpy()
    tr, te = train_test_split(np.arange(len(y_all)), test_size=TEST_SIZE, stratify=y_all, random_state=SEED)
    print(f"Tập con {len(y_all)} ảnh / {len(set(y_all))} người: train {len(tr)}, held-out {len(te)}")

    Xte_rt, found_te = realtime_embeddings(list(df["src_path"].iloc[te]), "held-out")
    spaths = stranger_paths(set(y_all), args.strangers)
    Xst_rt, found_st = realtime_embeddings(spaths, "người lạ")
    print(f"Held-out: detector {REALTIME_DETECTOR} tìm thấy mặt {found_te.mean():.1%} ({found_te.sum()}/{len(te)}); "
          f"người lạ: {found_st.mean():.1%} ({found_st.sum()}/{len(spaths)})")

    rows, sweep = [], []
    for algo in args.algos:
        model = classifiers.build(algo).fit(X_all[tr], y_all[tr])
        thr_old = train_model.calibrate_confidence_threshold(algo, X_all[tr], y_all[tr])   # cùng cách tính như lúc train

        def evaluate(X, found=None):
            pred = model.predict(X)
            conf = classifiers.scores(model, X).max(axis=1)
            return pred, conf

        # đường RetinaFace (embedding cache): mốc so sánh
        p_rf, c_rf = evaluate(X_all[te])
        ok_rf = p_rf == y_all[te]
        # đường realtime: chỉ các ảnh tìm thấy mặt
        Xf = Xte_rt[found_te]
        p_rt, c_rt = evaluate(Xf)
        yf = y_all[te][found_te]
        ok_rt = p_rt == yf
        c_st = evaluate(Xst_rt[found_st])[1]

        thr_new = float(np.percentile(c_rt[ok_rt], 5))
        n = len(te)

        def at(thr):
            accepted = c_rt >= thr
            return {
                "recall_correct": float((ok_rt & accepted).sum()) / n,        # đúng người và được chấp nhận (ảnh không tìm thấy mặt tính là hụt)
                "unknown_known": float((~accepted).sum()) / max(len(c_rt), 1),  # người quen bị gán Unknown
                "wrong_accepted": float((~ok_rt & accepted).sum()) / max(len(c_rt), 1),   # nhận nhầm sang người khác
                "stranger_accepted": float((c_st >= thr).mean()),
            }

        rows.append({
            "algo": algo, "n_heldout": n, "n_strangers": int(found_st.sum()),
            "detect_rate_realtime": round(float(found_te.mean()), 4),
            "acc_all_retinaface": round(float(ok_rf.mean()), 4),
            "acc_all_realtime": round(float(ok_rt.sum()) / n, 4),
            "acc_detected_realtime": round(float(ok_rt.mean()), 4),
            "delta_acc_all_points": round((float(ok_rt.sum()) / n - float(ok_rf.mean())) * 100, 2),
            "conf_correct_p5_retinaface": round(float(np.percentile(c_rf[ok_rf], 5)), 4),
            "conf_correct_p5_realtime": round(thr_new, 4), "conf_wrong_median_realtime": round(float(np.median(c_rt[~ok_rt])), 4) if (~ok_rt).any() else "",
            "conf_stranger_median": round(float(np.median(c_st)), 4),
            "threshold_model_oof": round(thr_old, 4), "threshold_proposed": round(thr_new, 4),
            "offset_proposed": round(thr_new - thr_old, 4),
            **{f"{k}_at_old": round(v, 4) for k, v in at(thr_old).items()},
            **{f"{k}_at_new": round(v, 4) for k, v in at(thr_new).items()},
        })
        for q in QUANTILES:
            thr = float(np.percentile(c_rt[ok_rt], q))
            sweep.append({"algo": algo, "drop_correct_percent": q, "threshold": round(thr, 4),
                          "offset_vs_oof": round(thr - thr_old, 4), **{k: round(v, 4) for k, v in at(thr).items()}})
        sweep.append({"algo": algo, "drop_correct_percent": "model_oof", "threshold": round(thr_old, 4), "offset_vs_oof": 0.0,
                      **{k: round(v, 4) for k, v in at(thr_old).items()}})

    pd.DataFrame(rows).to_csv(os.path.join(args.out, "live_threshold.csv"), index=False)
    pd.DataFrame(sweep).to_csv(os.path.join(args.out, "live_threshold_sweep.csv"), index=False)
    pd.set_option("display.width", 250)
    print("\n=== tóm tắt ===")
    print(pd.DataFrame(rows).T.to_string(header=False))
    print("\n=== quét ngưỡng (ngưỡng = phân vị q% của độ tin cậy các mẫu đoán đúng qua pipeline realtime) ===")
    print(pd.DataFrame(sweep).to_string(index=False))


if __name__ == "__main__":
    main()
