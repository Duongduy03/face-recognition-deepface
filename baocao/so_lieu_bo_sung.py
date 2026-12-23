"""Số liệu bổ sung cho báo cáo (baocao/), không đụng tới results/ của benchmark chính.

    python baocao/so_lieu_bo_sung.py cau_truc      # huấn luyện lại 10 mô hình trên tập train benchmark: đối chiếu độ đo, ghi quy mô mô hình
    python baocao/so_lieu_bo_sung.py tham_so       # ảnh hưởng của K (KNN) và C (SVM tuyến tính): 5-fold CHỈ trên tập train
    python baocao/so_lieu_bo_sung.py cap           # so sánh ghép cặp (McNemar) từ results/algorithms/predictions.csv
    python baocao/so_lieu_bo_sung.py demo          # 2 model demo trong output/ trên ảnh giữ lại và người lạ
    python baocao/so_lieu_bo_sung.py toc_do        # thời gian từng bước của 2 model demo trên máy này (50 ảnh gốc)

Kết quả ghi vào baocao/so_lieu/.
"""
import json
import math
import os
import platform
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import config  # noqa: E402,F401  (phải đứng trước deepface)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = os.path.join(ROOT, "baocao", "so_lieu")


def write_json(name, obj):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("Đã ghi", name, flush=True)


def bench_data():
    from benchmark import Data
    from face_pipeline import embed_dataset, load_bench_subset
    faces = load_bench_subset()
    X, _ = embed_dataset(config.BENCH_EMBEDDING, faces)
    return Data(faces, X)


def structure(name, m):
    """Quy mô mô hình đã huấn luyện, đọc từ chính đối tượng mô hình."""
    if name == "KNN":
        return {"so_vector_luu": len(m.knn.y_train), "so_chieu": m.knn.X_train.shape[1]}
    if name.startswith("SVM"):
        out = {"so_vector_ho_tro": int(m.n_support_.sum()), "so_bo_phan_loai_cap": len(m.classes_) * (len(m.classes_) - 1) // 2}
        if name == "SVM-RBF":
            out["gamma"] = float(m._gamma)
        return out
    if name == "LogisticRegression":
        return {"so_trong_so": int(m.coef_.size + m.intercept_.size), "so_vong_lap": int(np.max(m.n_iter_))}
    if name == "DecisionTree":
        return {"so_nut": int(m.tree_.node_count), "so_la": int(m.get_n_leaves()), "do_sau": int(m.get_depth())}
    if name in ("RandomForest", "ExtraTrees"):
        return {"so_cay": len(m.estimators_), "so_nut_tb": float(np.mean([t.tree_.node_count for t in m.estimators_])),
                "do_sau_tb": float(np.mean([t.get_depth() for t in m.estimators_])), "so_dac_trung_moi_nut": int(m.estimators_[0].max_features_)}
    if name == "GaussianNB":
        return {"so_tham_so": int(m.theta_.size + m.var_.size + m.class_prior_.size)}
    if name == "LDA":
        return {"so_truc_phan_biet": int(m.scalings_.shape[1]), "so_trong_so": int(m.coef_.size + m.intercept_.size)}
    if name == "MLP":
        return {"so_trong_so": int(sum(c.size for c in m.coefs_) + sum(b.size for b in m.intercepts_)),
                "so_epoch": int(m.n_iter_), "loss_cuoi": float(m.loss_)}


def cau_truc():
    import classifiers
    from benchmark import evaluate
    data = bench_data()
    old = pd.read_csv(os.path.join(config.ALGO_RESULTS_DIR, "metrics.csv")).set_index("algorithm")
    out = {"n_train": len(data.y_train), "n_test": len(data.y_test), "mo_hinh": {}}
    for name in config.CLASSIFIER_NAMES:
        m = classifiers.build(name).fit(data.X_train, data.y_train)
        met = evaluate(name, m, data)[0]
        row = structure(name, m)
        row["f1_macro_chay_lai"] = met["f1_macro"]
        row["f1_macro_bao_cao"] = float(old.loc[name, "f1_macro"])
        row["accuracy_chay_lai"] = met["accuracy"]
        row["accuracy_bao_cao"] = float(old.loc[name, "accuracy"])
        out["mo_hinh"][name] = row
        print(name, row, flush=True)
        del m
    write_json("cau_truc.json", out)


def tham_so():
    from benchmark import macro_prf
    from classifiers import KNNClassifier
    from sklearn.model_selection import StratifiedKFold
    from sklearn.svm import SVC
    data = bench_data()
    X, y = data.X_train, data.y_train      # không dùng tập test để thử tham số
    skf = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=config.SEED).split(X, y))
    rows = []
    trials = [("KNN", "K", k, lambda k=k: KNNClassifier(k)) for k in (1, 3, 5, 7, 9, 11, 15, 21)]
    trials += [("SVM-linear", "C", c, lambda c=c: SVC(kernel="linear", C=c)) for c in (0.01, 0.1, 1, 10, 100)]
    for algo, param, value, make in trials:
        f1, acc = [], []
        for tr, te in skf:
            pred = make().fit(X[tr], y[tr]).predict(X[te])
            f1.append(macro_prf(y[te], pred)[2])
            acc.append(float((pred == y[te]).mean()))
        rows.append({"algorithm": algo, "param": param, "value": value, "acc_mean": np.mean(acc), "acc_std": np.std(acc, ddof=1),
                     "f1_mean": np.mean(f1), "f1_std": np.std(f1, ddof=1)})
        print(rows[-1], flush=True)
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "tham_so.csv"), index=False)


def mcnemar(b, c):
    """p hai phía, nhị thức chính xác trên các mẫu hai bên trả lời khác nhau."""
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def cap():
    rows = []
    for level, path in (("109 người (tập chính)", os.path.join(config.ALGO_RESULTS_DIR, "predictions.csv")),
                        ("261 người", os.path.join(config.RESULTS_DIR, "scale", "p261", "predictions.csv"))):
        ok = pd.read_csv(path).pivot(index="face_path", columns="algorithm", values="correct").astype(bool)
        pairs = [("SVM-linear", a) for a in ok.columns if a != "SVM-linear"] + [("SVM-RBF", "KNN")]
        for a, b in pairs:
            only_a, only_b = int((ok[a] & ~ok[b]).sum()), int((~ok[a] & ok[b]).sum())
            rows.append({"muc": level, "n_test": len(ok), "a": a, "b": b, "chi_a_dung": only_a, "chi_b_dung": only_b,
                         "p": mcnemar(only_a, only_b)})
    df = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, "ghep_cap.csv"), index=False)
    print(df.to_string())


def list_faces(name):
    from face_pipeline import load_cached_faces, read_image_list
    keys = read_image_list(os.path.join(config.OUTPUT_DIR, "train_list", f"{name}.txt"))
    df = load_cached_faces(people={p for p, _ in keys})
    return df[[k in keys for k in zip(df["person"], df["filename"])]].reset_index(drop=True)


def demo_models():
    import classifiers
    return {a: classifiers.load(classifiers.model_file(a, config.BENCH_EMBEDDING)) for a in config.DEMO_ALGORITHMS}


def demo():
    import classifiers
    from face_pipeline import embed_dataset, read_image_list
    train = read_image_list(os.path.join(config.OUTPUT_DIR, "train_list", "train.txt"))
    test, strangers = list_faces("test"), list_faces("strangers")
    for df in (test, strangers):
        assert not (set(zip(df["person"], df["filename"])) & train), "ảnh kiểm thử bị lẫn vào tập train"
    assert not (set(strangers["person"]) & {p for p, _ in train}), "người lạ có mặt trong tập train"
    Xt, _ = embed_dataset(config.BENCH_EMBEDDING, test)
    Xs, _ = embed_dataset(config.BENCH_EMBEDDING, strangers)
    y = test["person"].to_numpy()
    out = {"n_anh_nguoi_quen": len(y), "n_nguoi_quen": len(set(y)), "n_nguoi_la": len(strangers),
           "khong_detect_duoc_quen": int((test["detected"] == 0).sum()), "khong_detect_duoc_la": int((strangers["detected"] == 0).sum()),
           "mo_hinh": {}}
    for a, (m, meta) in demo_models().items():
        pred, conf = m.predict(Xt), classifiers.scores(m, Xt).max(axis=1)
        unknown = conf < meta["threshold"]
        right = pred == y
        out["mo_hinh"][a] = {
            "n_train": meta["n_train"], "n_classes": meta["n_classes"], "trained_at": meta["trained_at"], "threshold": meta["threshold"],
            "dung_ten": int((right & ~unknown).sum()), "unknown": int(unknown.sum()), "nham_ten": int((~right & ~unknown).sum()),
            "accuracy_truoc_nguong": float(right.mean()),
            "nguoi_la_lot": int((classifiers.scores(m, Xs).max(axis=1) >= meta["threshold"]).sum())}
        print(a, out["mo_hinh"][a], flush=True)
    write_json("demo.json", out)


def toc_do():
    import classifiers
    from face_pipeline import detect_faces, embed_face, imread_unicode, largest_face
    test = list_faces("test").sample(50, random_state=config.SEED)
    imgs = [imread_unicode(p) for p in test["src_path"]]
    models = demo_models()
    embed_face(largest_face(detect_faces(imgs[0], drop_undetected=False))["face_bgr"], config.BENCH_EMBEDDING)
    detect, embed, cls = [], [], {a: [] for a in models}
    for img in imgs:
        t0 = time.perf_counter()
        face = largest_face(detect_faces(img, drop_undetected=False))["face_bgr"]
        t1 = time.perf_counter()
        x = embed_face(face, config.BENCH_EMBEDDING)[None, :]
        t2 = time.perf_counter()
        detect.append(t1 - t0)
        embed.append(t2 - t1)
        for a, (m, _) in models.items():
            t = time.perf_counter()
            m.predict(x)
            classifiers.scores(m, x)
            cls[a].append(time.perf_counter() - t)
    out = {"may": platform.processor(), "so_anh": len(imgs), "kich_thuoc_tb": [float(np.mean([i.shape[1] for i in imgs])), float(np.mean([i.shape[0] for i in imgs]))],
           "detect_ms": np.mean(detect) * 1000, "embed_ms": np.mean(embed) * 1000, "mo_hinh": {}}
    for a in models:
        c = np.mean(cls[a])
        out["mo_hinh"][a] = {"phan_loai_ms": c * 1000, "tong_ms": (np.mean(detect) + np.mean(embed) + c) * 1000,
                             "fps_end_to_end": 1 / (np.mean(detect) + np.mean(embed) + c)}
    print(out)
    write_json("toc_do.json", out)


if __name__ == "__main__":
    for step in sys.argv[1:]:
        globals()[step]()
