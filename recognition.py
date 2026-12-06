"""Hàm nhận diện thuần (không phụ thuộc Streamlit), dùng chung cho app.py và realtime.py.

Ba hàm đầu (draw_rounded_rectangle, predict_name_from_face, predict_name_with_algo) được chuyển NGUYÊN VĂN từ app.py để
trang upload không đổi hành vi (xem check_upload_regression.py). `draw_vietnamese_text` ở lại app.py; bản vẽ cho video là
`draw_results` bên dưới, là hàm mới.
"""
import config  # noqa: F401  (phải đứng trước deepface: đặt stdout UTF-8)
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import classifiers
from config import BENCH_EMBEDDING
from face_pipeline import embed_face


# =========================
# CHUYỂN NGUYÊN VĂN TỪ app.py
# =========================
def draw_rounded_rectangle(img, top_left, bottom_right, color, thickness=2, radius=15):
    """
    Vẽ khung bo góc bằng line + ellipse.
    """
    x1, y1 = top_left
    x2, y2 = bottom_right

    radius = int(min(radius, (x2 - x1) / 2, (y2 - y1) / 2))

    cv2.line(img, (x1 + radius, y1), (x2 - radius, y1), color, thickness)
    cv2.line(img, (x1 + radius, y2), (x2 - radius, y2), color, thickness)
    cv2.line(img, (x1, y1 + radius), (x1, y2 - radius), color, thickness)
    cv2.line(img, (x2, y1 + radius), (x2, y2 - radius), color, thickness)

    cv2.ellipse(img, (x1 + radius, y1 + radius), (radius, radius), 180, 0, 90, color, thickness)
    cv2.ellipse(img, (x2 - radius, y1 + radius), (radius, radius), 270, 0, 90, color, thickness)
    cv2.ellipse(img, (x1 + radius, y2 - radius), (radius, radius), 90, 0, 90, color, thickness)
    cv2.ellipse(img, (x2 - radius, y2 - radius), (radius, radius), 0, 0, 90, color, thickness)


def predict_name_from_face(face_bgr, model_name, knn_model):
    """Trả về (tên, khoảng cách tới mẫu gần nhất). Vượt ngưỡng của mô hình -> "Unknown"."""
    try:
        embedding = embed_face(face_bgr, model_name)
        pred = knn_model.predict(embedding)[0]

        dists, _ = knn_model.kneighbors(embedding)
        min_distance = float(dists[0])

        # Ngưỡng được hiệu chỉnh riêng cho từng mô hình khi train (train_model.py)
        if knn_model.threshold is not None and min_distance > knn_model.threshold:
            return "Unknown", min_distance

        return str(pred), min_distance

    except Exception as e:
        print(f"Error predicting: {e}")
        return "Unknown", None


def predict_name_with_algo(face_bgr, model, meta):
    """Trả về (tên, độ tin cậy) với một thuật toán trong classifiers.py. Độ tin cậy = điểm cao nhất của classifiers.scores
    (lớn hơn = chắc hơn; KNN là -khoảng cách tới láng giềng gần nhất). Dưới ngưỡng trong meta thì là "Unknown"."""
    try:
        embedding = embed_face(face_bgr, BENCH_EMBEDDING)[None, :]
        pred = str(model.predict(embedding)[0])
        confidence = float(classifiers.scores(model, embedding)[0].max())
        threshold = meta.get("threshold")
        if threshold is not None and confidence < threshold:
            return "Unknown", confidence
        return pred, confidence
    except Exception as e:
        print(f"Error predicting: {e}")
        return "Unknown", None


# =========================
# MỚI: DÙNG CHO VIDEO
# =========================
@dataclass
class FaceResult:
    box: tuple                     # (x, y, w, h) trên frame gốc
    name: str                      # "Unknown", tên người, hoặc "" khi chưa nhận diện xong
    confidence: float | None
    detect_conf: float             # độ tin cậy của detector
    track_id: int | None = None


def make_algo_predictor(model, meta, threshold_offset=0.0):
    """Trả về hàm face_bgr -> (name, confidence), bọc predict_name_with_algo.

    threshold_offset được cộng vào meta["threshold"] (dương = ngưỡng cao hơn = nhiều Unknown hơn). Đổi được khi đang chạy bằng
    cách gán `predictor.threshold_offset = x`. meta của model không bị sửa. Với offset 0 thì gọi y hệt predict_name_with_algo.
    """
    def predict(face_bgr):
        offset = predict.threshold_offset
        if offset and meta.get("threshold") is not None:
            return predict_name_with_algo(face_bgr, model, {**meta, "threshold": meta["threshold"] + offset})
        return predict_name_with_algo(face_bgr, model, meta)

    predict.threshold_offset = threshold_offset
    return predict


@lru_cache(maxsize=8)
def _font(font_size):
    # giống _load_font ở app.py: arial.ttf (Windows), DejaVuSans.ttf, rồi font mặc định của PIL; nhớ theo cỡ chữ
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, font_size)
        except OSError:
            continue
    return ImageFont.load_default()


# BGR cho cv2; với PIL phải đảo thành RGB. (draw_vietnamese_text ở app.py truyền BGR vào PIL nên nhãn Unknown ra xanh
# dương trong khi khung đỏ: lỗi cũ, giữ nguyên ở trang upload, hàm này làm đúng.)
_BGR_KNOWN, _BGR_UNKNOWN, _BGR_PENDING = (0, 255, 0), (0, 0, 255), (160, 160, 160)


def draw_results(frame_bgr, results, font_size=26):
    """Vẽ khung bo góc và nhãn cho TẤT CẢ mặt, sửa trực tiếp frame_bgr và trả về nó.

    Khung vẽ bằng cv2 cho mọi mặt trước; nhãn tiếng Việt vẽ bằng PIL với MỘT lần chuyển cho cả frame (bản cũ copy cả
    frame cho mỗi nhãn), nên chi phí không tăng theo số mặt. name == "" (chưa nhận diện xong): khung xám, chữ "...".
    Nhãn nằm trên khung; sát mép trên thì đặt bên trong khung.
    """
    labels = []
    for r in results:
        x, y, w, h = (int(v) for v in r.box)
        if not r.name:
            color = _BGR_PENDING
        elif r.name == "Unknown":
            color = _BGR_UNKNOWN
        else:
            color = _BGR_KNOWN
        draw_rounded_rectangle(frame_bgr, (x, y), (x + w, y + h), color, thickness=2, radius=15)
        ty = y - font_size - 8
        labels.append((r.name or "...", (x, ty if ty >= 0 else y + 4), color[::-1]))
    if not labels:
        return frame_bgr

    img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img)
    font = _font(font_size)
    max_x = frame_bgr.shape[1]
    for text, pos, rgb in labels:
        # nhãn sát mép phải: dịch sang trái cho khỏi bị cắt chữ
        pos = (max(0, min(pos[0], max_x - int(draw.textlength(text, font=font)) - 6)), pos[1])
        left, top, right, bottom = draw.textbbox(pos, text, font=font)
        draw.rectangle((left - 3, top - 2, right + 3, bottom + 2), fill=(0, 0, 0))   # nền đen cho dễ đọc trên video
        draw.text(pos, text, font=font, fill=rgb)
    frame_bgr[:] = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
    return frame_bgr
