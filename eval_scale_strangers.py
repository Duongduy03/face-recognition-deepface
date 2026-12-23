"""Tỷ lệ người lạ bị nhận thành người quen của 10 thuật toán ở từng mức trong results/scale/ (build_scale_lists.py).

    python eval_scale_strangers.py      # -> results/scale/strangers.csv (chạy benchmark.py cho các mức trước)

Người lạ: mỗi người một ảnh, không nằm ở mức nào; lấy từ các khuôn mặt đã cắt sẵn trong cache (không detect thêm),
danh sách ghi vào results/scale/strangers.txt và dùng chung cho mọi mức. Model train trên đúng phần train của
benchmark.py, ngưỡng Unknown lấy từ failure_summary.csv của mức đó.
"""
import glob
import os
import random

import pandas as pd

import classifiers
from benchmark import Data
from config import BENCH_EMBEDDING, CLASSIFIER_NAMES, SEED
from face_pipeline import embed_dataset, load_cached_faces, read_image_list

SCALE_DIR = os.path.join("results", "scale")
N_STRANGERS = 500


def select(df, keys):
    return df[[k in keys for k in zip(df["person"], df["filename"])]].reset_index(drop=True)


def main():
    levels = sorted(glob.glob(os.path.join(SCALE_DIR, "p*")), key=lambda d: int(os.path.basename(d)[1:]))
    cached = load_cached_faces()
    lists = {d: read_image_list(os.path.join(d, "images.txt")) for d in levels}

    path = os.path.join(SCALE_DIR, "strangers.txt")
    if not os.path.exists(path):
        known = {p for keys in lists.values() for p, _ in keys} | {"Dũng"}
        rng = random.Random(SEED)
        files = {p: sorted(g["filename"]) for p, g in cached.groupby("person") if p not in known}
        chosen = rng.sample(sorted(files), min(N_STRANGERS, len(files)))
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write("".join(f"{p}/{rng.choice(files[p])}\n" for p in sorted(chosen)))
    strangers = select(cached, read_image_list(path))
    Xs, _ = embed_dataset(BENCH_EMBEDDING, strangers)
    print(f"{len(strangers)} người lạ", flush=True)

    rows = []
    for d in levels:
        faces = select(load_cached_faces(people={p for p, _ in lists[d]}), lists[d])
        X, _ = embed_dataset(BENCH_EMBEDDING, faces)
        data = Data(faces, X)
        thresholds = pd.read_csv(os.path.join(d, "failure_summary.csv")).set_index("algorithm")["unknown_threshold"]
        for name in CLASSIFIER_NAMES:
            model = classifiers.build(name).fit(data.X_train, data.y_train)
            conf = classifiers.scores(model, Xs).max(axis=1)
            far = float((conf >= thresholds[name]).mean())
            rows.append({"people": int(os.path.basename(d)[1:]), "algorithm": name, "n_strangers": len(strangers),
                         "threshold": thresholds[name], "far": far})
            print(f"{os.path.basename(d)} {name}: {100 * far:.1f}%", flush=True)
            del model
            pd.DataFrame(rows).to_csv(os.path.join(SCALE_DIR, "strangers.csv"), index=False)


if __name__ == "__main__":
    main()
