"""Ba bộ ảnh lồng nhau để so 10 thuật toán khi số người tăng, cùng một quy tắc chọn ảnh.

    python build_scale_lists.py --exclude "Tên"      # -> results/scale/p<số người>/images.txt
    python benchmark.py --list results/scale/p<N>/images.txt --out results/scale/p<N>

Mức 1: 109 người của benchmark. Mức 2: mọi người có ít nhất 30 ảnh. Mức 3: mọi người có ít nhất 10 ảnh.
Mỗi người tối đa --cap ảnh, chọn ngẫu nhiên theo seed (ưu tiên ảnh đã cắt mặt), và dùng đúng các ảnh đó ở mọi mức.
Danh sách phụ thuộc cache lúc tạo nên không ghi đè file cũ (xóa results/scale/ nếu muốn tạo lại).
"""
import argparse
import os
import random

from config import DATASET_DIR, RESULTS_DIR, SEED
from face_pipeline import _list_dataset_images, load_cached_faces

SCALE_DIR = os.path.join(RESULTS_DIR, "scale")
MIN_IMAGES_LEVELS = (30, 10)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exclude", nargs="*", default=[], help="người không đưa vào so sánh")
    parser.add_argument("--cap", type=int, default=60)
    args = parser.parse_args()
    if os.path.exists(SCALE_DIR):
        parser.error(f"Đã có {SCALE_DIR}, xóa thư mục đó nếu muốn tạo lại")

    images = {}
    for person, filename in _list_dataset_images(DATASET_DIR):
        images.setdefault(person, []).append(filename)
    cached = load_cached_faces()
    cached = {p: set(g["filename"]) for p, g in cached.groupby("person")}
    with open(os.path.join(RESULTS_DIR, "algorithms", "subset_people.txt"), encoding="utf-8") as f:
        base = {line.strip() for line in f if line.strip()}

    levels = [base] + [{p for p, fs in images.items() if len(fs) >= k} - set(args.exclude) for k in MIN_IMAGES_LEVELS]

    chosen = {}
    for person in sorted(set().union(*levels)):
        rng = random.Random(f"{SEED}:{person}")     # mỗi người một seed: lựa chọn không đổi theo mức
        have = sorted(cached.get(person, set()) & set(images[person]))
        rest = sorted(set(images[person]) - set(have))
        rng.shuffle(have)
        rng.shuffle(rest)
        chosen[person] = sorted((have + rest)[:args.cap])

    for people in levels:
        rows = [f"{p}/{f}" for p in sorted(people) for f in chosen[p]]
        out = os.path.join(SCALE_DIR, f"p{len(people)}")
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "images.txt"), "w", encoding="utf-8", newline="\n") as f:
            f.write("".join(r + "\n" for r in rows))
        missing = sum(f not in cached.get(p, set()) for p in people for f in chosen[p])
        print(f"p{len(people)}: {len(rows)} ảnh, còn phải cắt mặt {missing} -> {out}")


if __name__ == "__main__":
    main()
