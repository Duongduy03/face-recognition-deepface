"""Thêm một người (hoặc ảnh mới của người đã có) vào model demo. app.py (trang Chụp ảnh) chạy file này ở tiến trình nền.

    python train_person.py "Tên thư mục trong dataset/"

Giai đoạn 1: cắt mặt + embed chỉ các ảnh mới, fit lại config.DEMO_ALGORITHMS trên toàn bộ danh sách train, giữ ngưỡng
Unknown cũ (SVM: cộng thêm số người mới) -> model dùng được ngay.
Giai đoạn 2: tính lại ngưỡng Unknown như train_model.py (5-fold out-of-fold) rồi thay ngưỡng tạm.

Danh sách train cộng dồn ở output/train_list/train.txt (chưa có thì bắt đầu từ tập benchmark), nên người đã học không mất.
Trạng thái ghi ở output/train_person.json, log ở output/train_person.log, model cũ sao lưu ở output/backup/.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback

from config import BENCH_EMBEDDING, DATASET_DIR, DEMO_ALGORITHMS, IMAGE_EXTS, OUTPUT_DIR, PIPELINE_FINGERPRINT

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_LIST = os.path.join(OUTPUT_DIR, "train_list", "train.txt")
TEST_LIST = os.path.join(OUTPUT_DIR, "train_list", "test.txt")     # ảnh để dành so model (build_train_list.py)
STATUS_FILE = os.path.join(OUTPUT_DIR, "train_person.json")
LOG_FILE = os.path.join(OUTPUT_DIR, "train_person.log")

MIN_PHOTOS = 1           # chủ dự án chọn: 1 ảnh là train được. Càng ít ảnh nhận càng kém (đo: 1 ảnh thì SVM-linear gần như không nhận ra)
MAX_NEW_PHOTOS = 60      # số ảnh mới tối đa thêm trong một lần bấm (mới nhất trước)
RUNNING = ("preparing", "training", "calibrating")
HEARTBEAT_S, STALE_S = 3, 30


# =========================
# TRẠNG THÁI (app.py đọc)
# =========================
def read_status():
    """dict trạng thái lần train gần nhất, hoặc None. Tiến trình chết giữa chừng (hết nhịp tim) thì coi là "failed"."""
    try:
        with open(STATUS_FILE, encoding="utf-8") as f:
            status = json.load(f)
    except (OSError, ValueError):
        return None
    if status.get("state") in RUNNING and time.time() - status.get("heartbeat", 0) > STALE_S:
        status.update(state="failed", message=f"Tiến trình train đã dừng giữa chừng (xem {LOG_FILE}).")
    return status


_STATUS_LOCK = threading.RLock()     # luồng nhịp tim và luồng train cùng ghi trạng thái


def _write_status(status):
    with _STATUS_LOCK:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        status["heartbeat"] = time.time()
        tmp = STATUS_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(status, f, ensure_ascii=False)
        _replace(tmp, STATUS_FILE)


def _replace(src, dst):
    """os.replace, thử lại vài lần: Windows không cho ghi đè file đang được mở (app đang nạp model)."""
    for attempt in range(20):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.5)


def start(person):
    """Chạy train ở tiến trình nền. False nếu đang có một lần train khác."""
    status = read_status()
    if status and status["state"] in RUNNING:
        return False
    _write_status({"state": "preparing", "person": person, "message": "Đang khởi động...", "started": time.time()})
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    with open(LOG_FILE, "w", encoding="utf-8") as log:
        subprocess.Popen([sys.executable, "-u", os.path.abspath(__file__), person], cwd=PROJECT_DIR, stdout=log,
                         stderr=subprocess.STDOUT, env={**os.environ, "PYTHONIOENCODING": "utf-8"}, creationflags=flags)
    return True


# =========================
# DANH SÁCH TRAIN
# =========================
def photos(person):
    """Tên các file ảnh của một người trong dataset/ (rỗng nếu chưa có thư mục)."""
    folder = os.path.join(DATASET_DIR, person)
    if not person or not os.path.isdir(folder):
        return []
    return [f for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXTS)]


def _read_lines(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def new_photos(person, rows):
    """Ảnh của người này chưa nằm trong danh sách train (bỏ các ảnh để dành test), mới nhất trước."""
    skip = set(rows) | set(_read_lines(TEST_LIST))
    files = [f for f in photos(person) if f"{person}/{f}" not in skip]
    files.sort(key=lambda f: os.path.getmtime(os.path.join(DATASET_DIR, person, f)), reverse=True)
    return files[:MAX_NEW_PHOTOS]


def training_rows():
    """Danh sách "<người>/<file>" mà model demo đang dùng."""
    rows = _read_lines(TRAIN_LIST)
    if rows:
        return rows
    from face_pipeline import load_bench_subset
    df = load_bench_subset()
    return [f"{p}/{f}" for p, f in zip(df["person"], df["filename"])]


# =========================
# TRAIN
# =========================
def _save_model(classifiers, model, path, meta):
    stem, ext = os.path.splitext(path)
    tmp = f"{stem}.tmp{ext}"
    classifiers.save(model, tmp, meta)
    _replace(tmp, path)


def _provisional_threshold(algo, old_meta, n_classes):
    """Ngưỡng tạm từ model cũ. Điểm "ovr" của SVM bằng số phiếu (tối đa = số người - 1) cộng một phần lẻ, nên khi thêm
    người thì ngưỡng dịch đúng bằng số người thêm; KNN (khoảng cách) giữ nguyên."""
    threshold = old_meta.get("threshold")
    if threshold is not None and algo.startswith("SVM"):
        threshold += n_classes - old_meta["n_classes"]
    return threshold


def run(person, status):
    def report(state, message, **extra):
        with _STATUS_LOCK:
            status.update(state=state, message=message, **extra)
            _write_status(status)
        print(message, flush=True)

    if len(photos(person)) < MIN_PHOTOS:
        raise ValueError(f"{person} mới có {len(photos(person))} ảnh, cần ít nhất {MIN_PHOTOS}.")

    report("preparing", "Đang đọc danh sách train...")
    import classifiers
    import train_model
    from face_pipeline import embed_dataset, ensure_face_cache

    rows = training_rows()
    added = new_photos(person, rows)
    rows = rows + [f"{person}/{f}" for f in added]
    keys = {tuple(r.split("/", 1)) for r in rows}
    report("preparing", f"Đang cắt mặt và embed {len(added)} ảnh mới...", added=len(added))
    faces = ensure_face_cache(only=keys)
    X, _ = embed_dataset(BENCH_EMBEDDING, faces)
    y = faces["person"].to_numpy()
    n_classes = len(set(y))
    if person not in set(y):
        raise ValueError(f"Không đọc được ảnh nào của {person}.")

    backup = os.path.join(OUTPUT_DIR, "backup", time.strftime("before_add_%Y%m%d_%H%M%S"))
    os.makedirs(backup, exist_ok=True)
    report("training", f"Đang train trên {len(y)} ảnh, {n_classes} người...", n_images=len(y), n_people=n_classes)
    for algo in DEMO_ALGORITHMS:
        path = classifiers.model_file(algo, BENCH_EMBEDDING)
        old_meta = {}
        if os.path.exists(path):
            shutil.copy2(path, backup)
            old_meta = classifiers.load(path)[1]
        threshold = _provisional_threshold(algo, old_meta, n_classes)
        if threshold is None:     # chưa từng train thuật toán này: không có ngưỡng cũ để tạm dùng
            threshold = train_model.calibrate_confidence_threshold(algo, X, y)
        model = classifiers.build(algo).fit(X, y)
        meta = {"algo": algo, "embedding": BENCH_EMBEDDING, "threshold": threshold,
                "unknown_percentile": train_model.CONF_PERCENTILE, "pipeline_fingerprint": PIPELINE_FINGERPRINT,
                "n_train": int(len(y)), "n_classes": n_classes, "trained_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        _save_model(classifiers, model, path, meta)

    os.makedirs(os.path.dirname(TRAIN_LIST), exist_ok=True)
    with open(TRAIN_LIST + ".tmp", "w", encoding="utf-8", newline="\n") as f:
        f.write("".join(r + "\n" for r in rows))
    _replace(TRAIN_LIST + ".tmp", TRAIN_LIST)

    ready_s = time.time() - status["started"]
    report("calibrating", f"Dùng được ngay. Đang tính lại ngưỡng Unknown ở nền...", ready_s=round(ready_s))
    for algo in DEMO_ALGORITHMS:
        path = classifiers.model_file(algo, BENCH_EMBEDDING)
        threshold = train_model.calibrate_confidence_threshold(algo, X, y)
        model, meta = classifiers.load(path)
        meta["threshold"] = threshold
        _save_model(classifiers, model, path, meta)
        print(f"{algo}: ngưỡng Unknown = {threshold:.4f}", flush=True)
    report("done", "Train xong.", total_s=round(time.time() - status["started"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("person")
    person = parser.parse_args().person

    status = read_status() or {}
    if status.get("person") != person or status.get("state") not in RUNNING:
        status = {"person": person, "started": time.time()}     # chạy tay từ dòng lệnh

    stop = threading.Event()

    def heartbeat():   # fit một mô hình có thể lâu hơn STALE_S, nên nhịp tim chạy ở luồng riêng
        while not stop.wait(HEARTBEAT_S):
            try:
                _write_status(status)
            except OSError:
                pass

    beat = threading.Thread(target=heartbeat, daemon=True)
    beat.start()
    try:
        run(person, status)
    except Exception as e:
        traceback.print_exc()
        status.update(state="failed", message=str(e))
        raise SystemExit(1)
    finally:
        stop.set()
        beat.join()
        _write_status(status)


if __name__ == "__main__":
    main()
