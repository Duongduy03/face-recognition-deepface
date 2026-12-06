"""Chứng minh trang upload ảnh không đổi sau khi sửa code (docs/realtime/PHASE_2_LOI_REALTIME.md, bước 1.1).

    python check_upload_regression.py --save      # chạy TRƯỚC khi sửa app.py: ghi results/realtime/upload_golden.json
    python check_upload_regression.py --compare   # chạy lại và so với bản đã ghi (OK, hoặc liệt kê khác biệt và thoát mã 1)

Mô phỏng đúng đường đi của trang upload bằng hàm thật, không cần trình duyệt: detect_faces (RetinaFace mặc định) rồi
app.predict_name_with_algo cho từng mặt, với từng thuật toán trong DEMO_ALGORITHMS (nạp bằng classifiers.load, không
dùng st.cache_resource). Ghi {khung, tên, độ tin cậy 6 chữ số}. Thêm một ảnh NHIỀU MẶT (ghép ngang 2 ảnh, mỗi ảnh
thu về cao 360 px bằng cv2.resize rồi np.hstack) và băm SHA1 của ảnh vẽ bằng app.draw_rounded_rectangle +
app.draw_vietnamese_text trên một ảnh cố định, để việc đổi hàm vẽ cũng bị phát hiện.

Ảnh: 3 ảnh đầu tiên (theo tên file) của Adriana Lima, Josh Radnor, Tom Hardy trong dataset/. Bản gốc của kế hoạch dùng ảnh
trong external/pins_demo_test/ nhưng thư mục đó không có trên máy này, nên đây là ảnh đã nằm trong tập train: đủ để chứng minh
"cùng ảnh, cùng kết quả trước và sau refactor", không dùng để đo độ chính xác. Tên `app.<hàm>` có ở cả trước và sau
refactor (app.py import lại các hàm đã chuyển), nên cùng một script chạy được ở cả hai bên. `import app` ngoài Streamlit
chạy được (in vài cảnh báo ScriptRunContext, bỏ qua).
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

# config phải được import trước deepface (stdout UTF-8)
from config import BENCH_EMBEDDING, DATASET_DIR, DEMO_ALGORITHMS, RESULTS_DIR
import classifiers
import cv2
from face_pipeline import detect_faces, imread_unicode

GOLDEN = os.path.join(RESULTS_DIR, "realtime", "upload_golden.json")
PEOPLE = ["Adriana Lima", "Josh Radnor", "Tom Hardy"]
CONF_TOL = 1e-5


def first_image(person):
    folder = os.path.join(DATASET_DIR, person)
    return os.path.join(folder, sorted(f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".jpeg", ".png")))[0])


def load_inputs():
    """[(nhãn, ảnh BGR)]: 3 ảnh một mặt và 1 ảnh ghép nhiều mặt."""
    singles = [(f"{p}/{os.path.basename(first_image(p))}", imread_unicode(first_image(p))) for p in PEOPLE]
    pair = []
    for p in (PEOPLE[2], PEOPLE[0]):
        img = imread_unicode(first_image(p))
        pair.append(cv2.resize(img, (max(1, int(img.shape[1] * 360 / img.shape[0])), 360)))
    return singles + [("multi:" + "+".join(PEOPLE[2:] + PEOPLE[:1]), np.hstack(pair))]


def draw_hash(app):
    """SHA1 của ảnh vẽ khung + nhãn tiếng Việt (cả nhãn quen và Unknown) trên ảnh cố định."""
    img = np.zeros((300, 480, 3), dtype=np.uint8)
    img[:] = np.linspace(0, 255, 480, dtype=np.uint8)[None, :, None]
    app.draw_rounded_rectangle(img, (40, 60), (200, 240), color=(129, 185, 16), thickness=3, radius=20)
    app.draw_rounded_rectangle(img, (260, 60), (440, 240), color=(68, 68, 239), thickness=3, radius=20)
    img = app.draw_vietnamese_text(img, "Nguyễn Văn Á", (40, 25), font_size=28, color=(16, 185, 129))
    img = app.draw_vietnamese_text(img, "Unknown", (260, 25), font_size=28, color=(239, 68, 68))
    return hashlib.sha1(np.ascontiguousarray(img).tobytes()).hexdigest()


def collect():
    import app   # sau config; ngoài Streamlit chỉ in cảnh báo ScriptRunContext

    models = {a: classifiers.load(classifiers.model_file(a, BENCH_EMBEDDING)) for a in DEMO_ALGORITHMS}
    entries = []
    for label, img in load_inputs():
        faces = detect_faces(img)
        for algo, (model, meta) in models.items():
            rows = []
            for f in faces:
                fa = f["facial_area"]
                name, conf = app.predict_name_with_algo(f["face_bgr"], model, meta)
                rows.append({"box": [fa["x"], fa["y"], fa["w"], fa["h"]], "name": name,
                             "confidence": None if conf is None else round(conf, 6)})
            entries.append({"image": label, "algo": algo, "n_faces": len(faces), "faces": rows})
    return {"entries": entries, "draw_sha1": draw_hash(app)}


def smoke_pages():
    """Chạy thật hai nhánh của trang upload (thuật toán phân loại và nguồn .npz) ngoài Streamlit, để bắt lỗi kiểu NameError
    mà so sánh số không thấy (st.* chạy ở chế độ "bare" nên không dựng giao diện). Trả về danh sách lỗi."""
    import app
    from knn_func import load_knn_from_npz

    class FakeUpload:
        def __init__(self, path):
            with open(path, "rb") as f:
                self._data = f.read()

        def read(self):
            return self._data

    problems = []
    fake = FakeUpload(first_image(PEOPLE[2]))
    algo_model, algo_meta = classifiers.load(classifiers.model_file(DEMO_ALGORITHMS[0], BENCH_EMBEDDING))
    knn = load_knn_from_npz(app.model_path(BENCH_EMBEDDING))
    cases = [(f"nhánh thuật toán ({DEMO_ALGORITHMS[0]})", lambda: app._recognize_upload(fake, DEMO_ALGORITHMS[0], None, algo_model, algo_meta, app.SOURCE_ALGO)),
             ("trang upload, nguồn thuật toán", lambda: app.page_nhan_dien(DEMO_ALGORITHMS[0], app.SOURCE_ALGO))]
    if knn is not None:
        cases += [("nhánh nguồn .npz", lambda: app._recognize_upload(fake, BENCH_EMBEDDING, knn, None, None, app.SOURCE_NPZ)),
                  ("trang upload, nguồn .npz", lambda: app.page_nhan_dien(BENCH_EMBEDDING, app.SOURCE_NPZ))]
    for label, call in cases:
        try:
            call()
        except Exception as e:
            problems.append(f"{label}: {type(e).__name__}: {e}")
    return problems


def diff(golden, now):
    problems = []
    if golden["draw_sha1"] != now["draw_sha1"]:
        problems.append(f"băm ảnh vẽ khác: {golden['draw_sha1']} -> {now['draw_sha1']}")
    old = {(e["image"], e["algo"]): e for e in golden["entries"]}
    new = {(e["image"], e["algo"]): e for e in now["entries"]}
    for key in sorted(set(old) | set(new)):
        if key not in old or key not in new:
            problems.append(f"{key}: chỉ có ở một bên")
            continue
        a, b = old[key], new[key]
        if a["n_faces"] != b["n_faces"]:
            problems.append(f"{key}: số mặt {a['n_faces']} -> {b['n_faces']}")
            continue
        for i, (fa, fb) in enumerate(zip(a["faces"], b["faces"])):
            if fa["box"] != fb["box"]:
                problems.append(f"{key} mặt {i}: khung {fa['box']} -> {fb['box']}")
            if fa["name"] != fb["name"]:
                problems.append(f"{key} mặt {i}: tên {fa['name']} -> {fb['name']}")
            ca, cb = fa["confidence"], fb["confidence"]
            if (ca is None) != (cb is None) or (ca is not None and abs(ca - cb) > CONF_TOL):
                problems.append(f"{key} mặt {i}: độ tin cậy {ca} -> {cb}")
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--save", action="store_true")
    group.add_argument("--compare", action="store_true")
    args = parser.parse_args()

    now = collect()
    smoke = smoke_pages()
    if args.save:
        os.makedirs(os.path.dirname(GOLDEN), exist_ok=True)
        with open(GOLDEN, "w", encoding="utf-8") as f:
            json.dump(now, f, ensure_ascii=False, indent=1)
        print(f"Đã ghi {GOLDEN}")
        for e in now["entries"]:
            print(f"  {e['image']:<42} {e['algo']:<11} {e['n_faces']} mặt: "
                  + "; ".join(f"{r['name']} ({r['confidence']})" for r in e["faces"]))
        print(f"  draw_sha1 = {now['draw_sha1']}")
        print("  chạy thử các nhánh trang upload:", "OK" if not smoke else smoke)
        return 0

    if not os.path.exists(GOLDEN):
        print(f"Chưa có {GOLDEN}: chạy --save trước khi sửa code.")
        return 2
    with open(GOLDEN, encoding="utf-8") as f:
        problems = diff(json.load(f), now) + [f"chạy trang upload lỗi, {p}" for p in smoke]
    if problems:
        print("KHÁC BIỆT:")
        print("\n".join("  " + p for p in problems))
        return 1
    print(f"OK ({len(now['entries'])} cặp ảnh x thuật toán giống bản tham chiếu, băm vẽ giống, độ tin cậy lệch <= {CONF_TOL}; "
          "các nhánh trang upload chạy không lỗi)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
