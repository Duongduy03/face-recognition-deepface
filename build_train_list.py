"""Tạo danh sách ảnh để train model demo trên nhiều người / nhiều ảnh hơn tập benchmark (không đụng tới benchmark).

    python build_train_list.py --team "Tên A" "Tên B"    # tên thư mục trong dataset/
    python train_model.py --train-list output/train_list/train.txt     # cắt mặt ảnh còn thiếu rồi train

Người được train: 109 người của benchmark, các bạn trong --team, và mọi người khác có ít nhất config.BENCH_MIN_IMAGES ảnh.
Ảnh: mọi ảnh đã cắt mặt của 109 người (không bớt), rồi thêm cho đủ --cap ảnh mỗi người; người mới lấy tối đa --cap ảnh.
Kèm hai danh sách để so model, KHÔNG nằm trong tập train: test.txt (tối đa --test ảnh mỗi người cũ còn thừa ảnh) và
strangers.txt (--strangers người không được train, mỗi người một ảnh).
Chạy lại khi cache đã có thêm ảnh sẽ ra danh sách khác, nên không ghi đè file cũ (xóa thư mục nếu muốn tạo lại).
"""
import argparse
import os
import random

from config import BENCH_MIN_IMAGES, DATASET_DIR, OUTPUT_DIR, SEED
from face_pipeline import _list_dataset_images, load_bench_subset, load_cached_faces

LIST_DIR = os.path.join(OUTPUT_DIR, "train_list")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--team", nargs="*", default=[], help="Người luôn được train, dù ít hơn số ảnh tối thiểu")
    parser.add_argument("--cap", type=int, default=60)
    parser.add_argument("--test", type=int, default=10)
    parser.add_argument("--strangers", type=int, default=500)
    args = parser.parse_args()
    if os.path.exists(os.path.join(LIST_DIR, "train.txt")):
        parser.error(f"Đã có {LIST_DIR}, xóa thư mục đó nếu muốn tạo lại")

    rng = random.Random(SEED)
    images = {}
    for person, filename in _list_dataset_images(DATASET_DIR):
        images.setdefault(person, []).append(filename)
    missing = [p for p in args.team if p not in images]
    if missing:
        parser.error(f"Không có thư mục trong dataset/: {missing}")

    old = set(load_bench_subset()["person"])
    cached = load_cached_faces(people=old | set(args.team))
    used = {p: set(g["filename"]) for p, g in cached.groupby("person")}
    new = sorted(p for p, files in images.items() if p not in old and p not in args.team and len(files) >= BENCH_MIN_IMAGES)

    train, test = [], []
    for person in sorted(old | set(args.team) | set(new)):
        have = used.get(person, set())
        rest = [f for f in images[person] if f not in have]
        rng.shuffle(rest)
        if person in args.team:
            chosen = sorted(have) + rest
        else:
            if person in old:
                held, rest = rest[:args.test], rest[args.test:]
                test += [f"{person}/{f}" for f in held]
            chosen = sorted(have) + rest[:max(0, args.cap - len(have))]
        train += [f"{person}/{f}" for f in chosen]

    trained = old | set(args.team) | set(new)
    others = sorted(p for p in images if p not in trained)
    strangers = [f"{p}/{rng.choice(sorted(images[p]))}" for p in rng.sample(others, min(args.strangers, len(others)))]

    os.makedirs(LIST_DIR, exist_ok=True)
    for name, rows in [("train", train), ("test", test), ("strangers", strangers)]:
        with open(os.path.join(LIST_DIR, f"{name}.txt"), "w", encoding="utf-8", newline="\n") as f:
            f.write("".join(r + "\n" for r in rows))
    print(f"Train: {len(train)} ảnh, {len(trained)} người ({len(old)} cũ, {len(args.team)} trong nhóm, {len(new)} mới)")
    print(f"Test (không train): {len(test)} ảnh. Người lạ (không train): {len(strangers)} ảnh. -> {LIST_DIR}")


if __name__ == "__main__":
    main()
