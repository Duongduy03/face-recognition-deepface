"""Vẽ hình cho báo cáo (baocao/hinh/). Biểu đồ đọc số từ results/ và baocao/so_lieu/, sơ đồ vẽ bằng matplotlib.

    python baocao/ve_hinh.py            # vẽ tất cả
    python baocao/ve_hinh.py h3_03      # chỉ vẽ một hình
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap  # noqa: E402
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

HINH = os.path.join(ROOT, "baocao", "hinh")
ALG = os.path.join("results", "algorithms")
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8f8f8a"
INK, INK2, GRID = "#191919", "#5c5c5c", "#e2e2e0"
FILL, FILL2, FILL3 = "#e3eefb", "#f3f3f1", "#fdeee4"
SEQ = LinearSegmentedColormap.from_list("seq", ["#eef5fd", "#9cc4f2", "#257de0", "#0b3a75"])
NAME = {"SVM-linear": "SVM tuyến tính", "SVM-RBF": "SVM RBF", "KNN": "KNN", "LogisticRegression": "Logistic Regression", "MLP": "MLP",
        "LDA": "LDA", "GaussianNB": "Gaussian NB", "ExtraTrees": "Extra Trees", "RandomForest": "Random Forest", "DecisionTree": "Decision Tree"}
DEMO = ("SVM-linear", "KNN")
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11, "axes.edgecolor": "#b9b9b6", "text.color": INK,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "mathtext.fontset": "cm"})


_subplots = plt.subplots


def _scaled(*a, figsize=None, **k):
    """Thu nhỏ khung hình (giữ cỡ chữ) để chữ đọc được khi hình rộng ~15 cm trên trang A4."""
    return _subplots(*a, figsize=(figsize[0] * 0.8, figsize[1] * 0.84), **k)


plt.subplots = _scaled


def vn(v, d=4):
    return f"{v:.{d}f}".replace(".", ",")


def save(fig, name):
    os.makedirs(HINH, exist_ok=True)
    fig.savefig(os.path.join(HINH, name + ".png"), dpi=200, bbox_inches="tight", facecolor="white", pad_inches=0.08)
    plt.close(fig)


# =========================
# HÀM VẼ SƠ ĐỒ
# =========================
def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w * 0.58, h * 0.56))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, fill=FILL, edge=BLUE, size=10, bold=False, r=0.15, ls="-", color=INK, va="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fill, ec=edge, lw=1.2, ls=ls, zorder=2))
    ty = y + h / 2 if va == "center" else y + h - 0.22
    t = ax.text(x + w / 2, ty, text, ha="center", va=va, fontsize=size, fontweight="bold" if bold else "normal", zorder=3, color=color, linespacing=1.3)
    ax.apply_aspect()
    room = (ax.transData.transform((x + w, 0)) - ax.transData.transform((x, 0)))[0] * 0.93
    have = t.get_window_extent(ax.figure.canvas.get_renderer()).width
    if have > room:      # chữ rộng hơn khối: thu nhỏ vừa đủ
        t.set_fontsize(size * room / have)


def arrow(ax, a, b, text=None, dx=0, dy=0.2, size=9, ls="-", color=INK2, style="-|>", rad=0, ha="center"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=12, lw=1.2, color=color, ls=ls, zorder=1.5, shrinkA=1, shrinkB=1,
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((a[0] + b[0]) / 2 + dx, (a[1] + b[1]) / 2 + dy, text, ha=ha, va="center", fontsize=size, color=INK2, zorder=4)


def diamond(ax, cx, cy, w, h, text, size=9.5):
    ax.add_patch(plt.Polygon([(cx - w / 2, cy), (cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2)], closed=True, fc=FILL3, ec=ORANGE, lw=1.2, zorder=2))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=size, zorder=3, linespacing=1.2)


def flow(ax, y, h, items, x0=0.1, gap=0.7, size=10):
    """Chuỗi khối trái sang phải: items = [(độ rộng, chữ, màu nền, màu viền)]."""
    x = x0
    for i, (w, text, fill, edge) in enumerate(items):
        box(ax, x, y, w, h, text, fill, edge, size)
        if i:
            arrow(ax, (x - gap, y + h / 2), (x, y + h / 2))
        x += w + gap


IO = (FILL2, GRAY)
ST = (FILL, BLUE)


# =========================
# CHƯƠNG 2: SƠ ĐỒ KIẾN TRÚC
# =========================
def h2_01():
    fig, ax = canvas(20, 7.6)
    box(ax, 0.1, 4.4, 2.6, 2.2, "Ảnh đầu vào\n(một hoặc\nnhiều mặt)", *IO)
    box(ax, 3.5, 4.4, 3.7, 2.2, "TẦNG 1\nPhát hiện, căn chỉnh\nRetinaFace", *ST)
    box(ax, 8.0, 4.4, 3.7, 2.2, "TẦNG 2\nTrích đặc trưng\nArcFace → $\\mathbf{x}\\in\\mathbb{R}^{512}$", *ST)
    box(ax, 12.5, 4.4, 2.6, 2.2, "Chuẩn hóa L2\n$\\Vert\\mathbf{x}\\Vert=1$", *ST)
    box(ax, 15.9, 4.4, 4.0, 2.2, "TẦNG 3\nPhân loại\n1 trong 10 mô hình", FILL3, ORANGE, bold=True)
    for a, b in ((2.7, 3.5), (7.2, 8.0), (11.7, 12.5), (15.1, 15.9)):
        arrow(ax, (a, 5.5), (b, 5.5))
    diamond(ax, 17.9, 2.2, 4.0, 2.2, "Độ tin cậy\n≥ ngưỡng?")
    arrow(ax, (17.9, 4.4), (17.9, 3.3))
    box(ax, 10.9, 2.5, 3.4, 0.95, "Tên người", *IO)
    box(ax, 10.9, 0.95, 3.4, 0.95, "Unknown (người lạ)", *IO)
    arrow(ax, (15.95, 2.35), (14.3, 2.95), "Có", dy=0.28)
    arrow(ax, (15.95, 2.05), (14.3, 1.45), "Không", dx=0.25, dy=-0.38)
    ax.add_patch(Rectangle((3.25, 4.05), 12.1, 3.0, fc="none", ec=GRAY, ls="--", lw=1))
    ax.text(9.3, 7.28, "Phần dùng chung, giữ cố định cho cả 10 mô hình", ha="center", fontsize=10, color=INK2)
    ax.text(17.9, 7.0, "Phần được so sánh", ha="center", fontsize=10, color=ORANGE)
    save(fig, "h2_01")


def h2_02():
    fig, ax = canvas(20, 8.4)
    box(ax, 0.1, 3.0, 2.3, 2.2, "Ảnh\nđầu vào\n(H×W×3)", *IO)
    for i, (n, s) in enumerate((("C2", 1), ("C3", 8), ("C4", 16), ("C5", 32))):
        h = 5.2 - i * 0.9
        box(ax, 3.3 + i * 1.35, 4.1 - h / 2, 1.05, h, n, *ST, bold=True)
        if i:
            arrow(ax, (3.3 + i * 1.35 - 0.3, 4.1), (3.3 + i * 1.35, 4.1))
    arrow(ax, (2.4, 4.1), (3.3, 4.1))
    ax.text(5.9, 0.55, "Mạng xương sống ResNet-50\n(C3, C4, C5 nối ngang sang FPN)", ha="center", fontsize=10, color=INK2)
    ys = (6.2, 3.55, 0.95)
    lab = (("P3 (bước 8)\nmặt nhỏ", "anchor 16, 32"), ("P4 (bước 16)\nmặt vừa", "anchor 64, 128"), ("P5 (bước 32)\nmặt lớn", "anchor 256, 512"))
    for y, (t, a) in zip(ys, lab):
        box(ax, 9.6, y, 2.6, 1.3, t, *ST, size=9.5)
        box(ax, 12.9, y, 2.4, 1.3, "Mô-đun\nngữ cảnh SSH", *ST, size=9.5)
        arrow(ax, (12.2, y + 0.65), (12.9, y + 0.65))
        arrow(ax, (15.3, y + 0.65), (16.4, 4.2 + (y - 3.55) * 0.42))
        ax.text(10.9, y - 0.24, a, ha="center", fontsize=8.5, color=INK2)
        arrow(ax, (8.4, 4.1), (9.6, y + 0.65))
    ax.text(10.9, 7.95, "Kim tự tháp đặc trưng (FPN)", ha="center", fontsize=10, color=INK2)
    box(ax, 16.4, 2.0, 3.5, 4.3, "Ba đầu ra mỗi anchor:\n\n1. Có mặt / không\n2. Khung (x, y, w, h)\n3. Năm điểm mốc\n(2 mắt, mũi,\n2 khóe miệng)", FILL3, ORANGE, 9.5)
    save(fig, "h2_02")


def h2_03():
    fig, ax = canvas(20, 5.4)
    items = [(1.9, "Khuôn mặt\n112×112×3", *IO), (1.7, "Conv 3×3\n64 kênh", *ST), (1.75, "Khối 2\n3 × 64", *ST), (1.75, "Khối 3\n4 × 128", *ST),
             (1.75, "Khối 4\n6 × 256", *ST), (1.75, "Khối 5\n3 × 512", *ST), (1.95, "BN, Dropout\nFlatten", *ST), (1.6, "FC 512\nBN", *ST),
             (1.75, "Vector\n512 chiều", FILL3, ORANGE)]
    flow(ax, 2.9, 1.7, items, gap=0.42, size=9.2)
    ax.text(8.6, 5.0, "Mạng xương sống kiểu ResNet-34: các khối dư (residual block) có đường nối tắt", ha="center", fontsize=10, color=INK2)
    for i, t in enumerate(("112×112", "56×56", "28×28", "14×14", "7×7")):
        ax.text((3.28, 5.42, 7.6, 9.77, 11.94)[i], 2.6, t, ha="center", fontsize=8.5, color=INK2)
    box(ax, 6.0, 0.2, 13.8, 1.7, "Chỉ dùng lúc huấn luyện ArcFace: hàm mất mát biên góc cộng (Additive Angular Margin)\n"
        "ép ảnh cùng một người gần nhau, đẩy ảnh khác người ra xa trên mặt cầu", "white", GRAY, 9.5, ls="--")
    arrow(ax, (18.95, 2.9), (18.95, 1.9), ls="--")
    save(fig, "h2_03")


def _toy(seed=3, n=16):
    rng = np.random.default_rng(seed)
    a = rng.normal((-1.35, -0.55), 0.55, (n, 2))
    b = rng.normal((1.25, 0.65), 0.55, (n, 2))
    return np.vstack([a, b]), np.array([0] * n + [1] * n)


def _pair(w=11, h=4.0, ratio=(1.05, 1.5)):
    fig, (l, r) = plt.subplots(1, 2, figsize=(w, h), gridspec_kw={"width_ratios": ratio, "wspace": 0.06})
    for s in l.spines.values():
        s.set_visible(True)
    l.set_xticks([])
    l.set_yticks([])
    r.axis("off")
    r.set_aspect("equal")
    return fig, l, r


def _two_class(ax, X, y, size=42):
    ax.scatter(*X[y == 0].T, s=size, c=BLUE, edgecolor="white", linewidth=1, label="Người A", zorder=3)
    ax.scatter(*X[y == 1].T, s=size, c=ORANGE, marker="s", edgecolor="white", linewidth=1, label="Người B", zorder=3)


def _vflow(ax, texts, w=9.6, h=1.05, gap=0.45, last=True):
    n = len(texts)
    H = n * h + (n - 1) * gap
    ax.set_xlim(-0.3, w + 0.3)
    ax.set_ylim(-0.1, H + 0.1)
    for i, t in enumerate(texts):
        y = H - (i + 1) * h - i * gap
        st = IO if i == 0 else (FILL3, ORANGE) if (last and i == n - 1) else ST
        box(ax, 0, y, w, h, t, *st, size=10)
        if i:
            arrow(ax, (w / 2, y + h + gap), (w / 2, y + h))


def h2_04():
    fig, l, r = _pair()
    X, y = _toy(5)
    q = np.array([0.12, 0.1])
    d = np.linalg.norm(X - q, axis=1)
    idx = np.argsort(d)[:3]
    _two_class(l, X, y)
    for i in idx:
        l.plot([q[0], X[i, 0]], [q[1], X[i, 1]], c=INK2, lw=1.2, zorder=2)
    l.add_patch(Circle(q, d[idx[-1]] * 1.06, fc="none", ec=INK2, ls="--", lw=1.1))
    l.scatter(*q, s=150, marker="*", c=INK, zorder=4, label="Khuôn mặt cần nhận diện")
    l.set_aspect("equal")
    l.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=8.5, frameon=False, handletextpad=0.2, columnspacing=1)
    l.set_title("K = 3 láng giềng gần nhất", fontsize=10.5, color=INK2)
    _vflow(r, ["Vector cần nhận diện $\\mathbf{x}$ (512 chiều)", "Tính khoảng cách Euclid tới toàn bộ 4.367 vector huấn luyện",
               "Sắp xếp, lấy K = 3 vector gần nhất", "Bỏ phiếu đa số (hòa phiếu: chọn láng giềng gần nhất)", "Tên người; độ tin cậy = −khoảng cách nhỏ nhất"])
    save(fig, "h2_04")


def _svm_plot(ax, kernel, X, y, **kw):
    from sklearn.svm import SVC
    m = SVC(kernel=kernel, **kw).fit(X, y)
    x0, x1, y0, y1 = X[:, 0].min() - .6, X[:, 0].max() + .6, X[:, 1].min() - .6, X[:, 1].max() + .6
    gx, gy = np.meshgrid(np.linspace(x0, x1, 300), np.linspace(y0, y1, 300))
    Z = m.decision_function(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
    ax.contour(gx, gy, Z, levels=[-1, 0, 1], colors=[INK2, INK, INK2], linestyles=["--", "-", "--"], linewidths=[1, 1.8, 1])
    _two_class(ax, X, y)
    ax.scatter(*m.support_vectors_.T, s=130, facecolor="none", edgecolor=INK, linewidth=1.2, zorder=4, label="Vector hỗ trợ")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=8.5, frameon=False, handletextpad=0.2, columnspacing=1)


def h2_05():
    fig, l, r = _pair()
    X, y = _toy(3)
    _svm_plot(l, "linear", X, y, C=1)
    l.set_title("Siêu phẳng (nét liền) và lề (nét đứt)", fontsize=10.5, color=INK2)
    _vflow(r, ["Vector cần nhận diện $\\mathbf{x}$ (512 chiều)", "5.886 bộ phân loại hai lớp, mỗi cặp người một siêu phẳng\n$\\mathrm{sign}(\\mathbf{w}^T\\mathbf{x}+b)$",
               "Mỗi bộ bỏ một phiếu cho một trong hai người", "Cộng phiếu theo từng người (109 người)", "Người nhiều phiếu nhất; độ tin cậy = điểm “ovr” lớn nhất"])
    save(fig, "h2_05")


def h2_06():
    fig, l, r = _pair()
    rng = np.random.default_rng(1)
    t = rng.uniform(0, 2 * np.pi, 22)
    a = rng.normal(0, 0.42, (16, 2))
    b = np.c_[np.cos(t), np.sin(t)] * rng.normal(1.75, 0.18, 22)[:, None]
    X, y = np.vstack([a, b]), np.array([0] * 16 + [1] * 22)
    _svm_plot(l, "rbf", X, y, C=10, gamma="scale")
    l.set_title("Ranh giới cong nhờ hàm nhân RBF", fontsize=10.5, color=INK2)
    _vflow(r, ["Vector cần nhận diện $\\mathbf{x}$ (512 chiều)", "Tính hàm nhân với từng vector hỗ trợ\n$K(\\mathbf{x}_i,\\mathbf{x})=\\exp(-\\gamma\\Vert\\mathbf{x}_i-\\mathbf{x}\\Vert^2)$",
               "Tổng có trọng số cho mỗi cặp người\n$\\Sigma_i\\,\\alpha_i y_i K(\\mathbf{x}_i,\\mathbf{x})+b$ (5.886 cặp)", "Bỏ phiếu theo cặp như SVM tuyến tính", "Người nhiều phiếu nhất; độ tin cậy = điểm “ovr” lớn nhất"])
    save(fig, "h2_06")


def _layer(ax, x, ys, color, r=0.23, dots=None):
    for y in ys:
        ax.add_patch(Circle((x, y), r, fc="white", ec=color, lw=1.4, zorder=3))
    if dots is not None:
        ax.text(x, dots, "⋮", ha="center", va="center", fontsize=15, color=INK2, zorder=4)


def _connect(ax, xa, ya, xb, yb, color="#b8cfe9"):
    for a in ya:
        for b in yb:
            ax.plot([xa, xb], [a, b], c=color, lw=0.6, zorder=1)


def h2_07():
    fig, ax = canvas(20, 7.2)
    yi, yo = [5.9, 5.0, 4.1, 1.7], [5.5, 4.6, 2.1]
    _connect(ax, 4.2, yi, 9.2, yo)
    _layer(ax, 4.2, yi, GRAY, dots=2.9)
    _layer(ax, 9.2, yo, BLUE, dots=3.35)
    for y, t in zip(yi, ("$x_1$", "$x_2$", "$x_3$", "$x_{512}$")):
        ax.text(3.7, y, t, ha="right", va="center", fontsize=12)
    for y, t in zip(yo, ("$z_1$", "$z_2$", "$z_{109}$")):
        ax.text(9.2, y + 0.42, t, ha="center", va="center", fontsize=11)
        arrow(ax, (9.45, y), (11.9, y))
        arrow(ax, (14.7, y), (16.2, y))
    box(ax, 11.9, 1.4, 2.8, 4.8, "Softmax\n\n$p_k=\\dfrac{e^{z_k}}{\\sum_j e^{z_j}}$", *ST, size=12)
    for y, t in zip(yo, ("P(người 1)", "P(người 2)", "P(người 109)")):
        ax.text(16.4, y, t, va="center", fontsize=11)
    ax.text(17.3, 3.35, "⋮", fontsize=15, color=INK2, va="center")
    ax.text(4.2, 0.75, "Đầu vào\n512 đặc trưng", ha="center", va="center", fontsize=10, color=INK2)
    ax.text(9.2, 0.75, "109 điểm tuyến tính\n$z_k=\\mathbf{w}_k^T\\mathbf{x}+b_k$", ha="center", va="center", fontsize=10, color=INK2)
    ax.text(17.3, 0.75, "Chọn người có\nxác suất lớn nhất", ha="center", va="center", fontsize=10, color=INK2)
    save(fig, "h2_07")


def _tree(ax, cx, top, w, dy, depth, r=0.2, hi=None, color=BLUE):
    """Cây nhị phân nhỏ, hi = chuỗi 'L'/'R' của đường đi được tô đậm."""
    def rec(x, y, ww, d, path):
        on = hi is not None and hi.startswith(path)
        leaf = d == depth
        if not leaf:
            for s, sg in (("L", -1), ("R", 1)):
                nx = x + sg * ww / 4
                e = hi is not None and hi.startswith(path + s)
                ax.plot([x, nx], [y, y - dy], c=ORANGE if e else "#a9bfd8", lw=2.2 if e else 1, zorder=1)
                rec(nx, y - dy, ww / 2, d + 1, path + s)
        ax.add_patch((Rectangle((x - r, y - r), 2 * r, 2 * r) if leaf else Circle((x, y), r)))
        ax.patches[-1].set(fc=FILL3 if on else "white", ec=ORANGE if on else color, lw=1.4, zorder=3)
    rec(cx, top, w, 0, "")


def h2_08():
    fig, ax = canvas(20, 7.4)
    pts = {"": (10, 6.4), "L": (5.4, 4.1), "R": (14.6, 4.1), "LL": (3.0, 1.6), "LR": (7.8, 1.6), "RL": (12.2, 1.6), "RR": (17.0, 1.6)}
    txt = {"": "$x_{17}\\leq 0{,}021$ ?", "L": "$x_{305}\\leq -0{,}034$ ?", "R": "$x_{88}\\leq 0{,}009$ ?"}
    for k, (x, y) in pts.items():
        if len(k) < 2:
            for s in "LR":
                on = "LR".startswith(k + s)
                nx, ny = pts[k + s]
                arrow(ax, (x, y - 0.55), (nx, ny + 0.55), color=ORANGE if on else INK2)
                ax.text((x + nx) / 2 + (-0.75 if s == "L" else 0.75), (y + ny) / 2 + 0.12, "Đúng" if s == "L" else "Sai", ha="center", fontsize=9.5, color=INK2)
            box(ax, x - 2.0, y - 0.55, 4.0, 1.1, txt[k], *ST, size=11)
        else:
            on = k == "LR"
            box(ax, x - 1.5, y - 0.55, 3.0, 1.1, {"LL": "Lá: người A", "LR": "Lá: người B", "RL": "Lá: người C", "RR": "… chia tiếp"}[k], *((FILL3, ORANGE) if on else IO), size=10.5)
    ax.text(10, 0.35, "Mỗi nút chỉ hỏi về một chiều của vector. Đường màu cam: đường đi của một khuôn mặt từ gốc tới lá. Số trong nút là ví dụ minh họa.", ha="center", fontsize=9.5, color=INK2)
    save(fig, "h2_08")


def _forest(name, top, sub, note):
    fig, ax = canvas(20, 9.0)
    box(ax, 6.5, 7.8, 7.0, 1.0, "Tập huấn luyện: 4.367 vector 512 chiều", *IO)
    for cx, t, hi in ((3.2, "Cây 1", "LR"), (8.6, "Cây 2", "RL"), (16.4, "Cây 300", "LL")):
        box(ax, cx - 2.2, 5.9, 4.4, 1.15, top, *ST, size=9.5)
        arrow(ax, (10, 7.8), (cx, 7.05))
        arrow(ax, (cx, 5.9), (cx, 5.25))
        _tree(ax, cx, 5.0, 4.2, 0.95, 2, hi=hi)
        ax.text(cx - 1.9, 4.75, t, ha="center", fontsize=10, color=INK2)
        arrow(ax, (cx, 2.75), (10, 1.95))
    ax.text(12.5, 4.1, "…", fontsize=24, ha="center", color=INK2)
    box(ax, 4.2, 0.95, 11.6, 1.0, "Lấy trung bình xác suất của 300 cây, chọn người có xác suất cao nhất", FILL3, ORANGE, 10)
    ax.text(10, 0.4, note, ha="center", fontsize=9.5, color=INK2)
    save(fig, name)


def h2_09():
    _forest("h2_09", "Lấy mẫu lặp lại\n(bootstrap)", "", "Mỗi nút: chọn ngẫu nhiên 22/512 đặc trưng, tìm ngưỡng cắt tốt nhất.")


def h2_10():
    _forest("h2_10", "Dùng toàn bộ tập\nhuấn luyện", "", "Mỗi nút: chọn ngẫu nhiên 22/512 đặc trưng, ngưỡng cắt cũng lấy ngẫu nhiên rồi giữ phép cắt tốt nhất.")


def h2_11():
    fig, l, r = _pair()
    x = np.linspace(-4, 5, 400)
    g = lambda m, s: np.exp(-(x - m) ** 2 / (2 * s * s)) / (s * np.sqrt(2 * np.pi))
    l.fill_between(x, g(-0.9, 0.9), color=BLUE, alpha=0.18, lw=0)
    l.fill_between(x, g(1.7, 1.15), color=ORANGE, alpha=0.18, lw=0)
    l.plot(x, g(-0.9, 0.9), c=BLUE, lw=2)
    l.plot(x, g(1.7, 1.15), c=ORANGE, lw=2)
    l.axvline(0.1, c=INK, ls="--", lw=1.2)
    l.text(0.2, 0.47, "$x_j$ của khuôn mặt mới", fontsize=9.5)
    l.text(-3.7, 0.33, "Người A", fontsize=10, color=INK)
    l.text(2.75, 0.27, "Người B", fontsize=10, color=INK)
    l.set_ylim(0, 0.52)
    l.set_title("Phân phối chuẩn của một đặc trưng theo từng người", fontsize=10.5, color=INK2)
    _vflow(r, ["Vector cần nhận diện $\\mathbf{x}$ (512 chiều)", "Với mỗi người c: 512 phân phối chuẩn riêng $N(\\mu_{cj},\\sigma^2_{cj})$",
               "Cộng log xác suất của 512 chiều (coi là độc lập)\nvà log xác suất tiên nghiệm P(c)", "Chuẩn hóa thành xác suất hậu nghiệm P(c | x)", "Người có xác suất hậu nghiệm lớn nhất"])
    save(fig, "h2_11")


def h2_12():
    fig, l, r = _pair()
    rng = np.random.default_rng(4)
    C = np.array([[1.0, 0.72], [0.72, 0.75]])
    A = rng.multivariate_normal((-0.9, 0.75), C * 0.35, 28)
    B = rng.multivariate_normal((0.9, -0.55), C * 0.35, 28)
    X, y = np.vstack([A, B]), np.array([0] * 28 + [1] * 28)
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    w = LinearDiscriminantAnalysis().fit(X, y).coef_[0]
    w = w / np.linalg.norm(w)
    _two_class(l, X, y, 34)
    o = np.array([-1.4, -2.6])
    t = np.linspace(-3.4, 3.9, 2)
    l.plot(*(o[:, None] + w[:, None] * t), c=INK, lw=1.6)
    for M, c in ((A, BLUE), (B, ORANGE)):
        p = o + ((M - o) @ w)[:, None] * w
        l.scatter(*p.T, s=14, c=c, zorder=4)
        l.plot([M.mean(0)[0], (o + ((M.mean(0) - o) @ w) * w)[0]], [M.mean(0)[1], (o + ((M.mean(0) - o) @ w) * w)[1]], c=c, ls="--", lw=1.1)
    l.set_aspect("equal", adjustable="datalim")
    l.legend(loc="upper left", fontsize=8.5, frameon=False)
    l.set_title("Chiếu lên trục phân biệt (đường đen)", fontsize=10.5, color=INK2)
    _vflow(r, ["Vector cần nhận diện $\\mathbf{x}$ (512 chiều)", "Mỗi người một tâm $\\mathbf{\\mu}_c$; mọi người chung một ma trận\nhiệp phương sai $\\mathbf{\\Sigma}$",
               "109 hàm phân biệt tuyến tính\n$\\delta_c(\\mathbf{x})=\\mathbf{x}^T\\Sigma^{-1}\\mu_c-\\frac{1}{2}\\mu_c^T\\Sigma^{-1}\\mu_c+\\log P(c)$", "Đổi thành xác suất bằng softmax", "Người có xác suất lớn nhất"])
    save(fig, "h2_12")


def h2_13():
    fig, ax = canvas(20, 7.6)
    a, b, c = [6.2, 5.2, 4.2, 1.8], [6.5, 5.6, 4.7, 3.8, 1.5], [5.6, 4.6, 2.2]
    _connect(ax, 4.0, a, 9.6, b)
    _connect(ax, 9.6, b, 15.0, c)
    _layer(ax, 4.0, a, GRAY, dots=3.0)
    _layer(ax, 9.6, b, BLUE, dots=2.65)
    _layer(ax, 15.0, c, ORANGE, dots=3.4)
    for y, t in zip(a, ("$x_1$", "$x_2$", "$x_3$", "$x_{512}$")):
        ax.text(3.5, y, t, ha="right", va="center", fontsize=12)
    for y, t in zip(c, ("P(người 1)", "P(người 2)", "P(người 109)")):
        ax.text(15.5, y, t, va="center", fontsize=11)
    ax.text(4.0, 0.6, "Lớp vào\n512 nơ-ron", ha="center", va="center", fontsize=10, color=INK2)
    ax.text(9.6, 0.6, "Lớp ẩn\n256 nơ-ron, ReLU", ha="center", va="center", fontsize=10, color=INK2)
    ax.text(15.0, 0.6, "Lớp ra\n109 nơ-ron, softmax", ha="center", va="center", fontsize=10, color=INK2)
    ax.text(6.8, 7.15, "$\\mathbf{W}_1$: 512×256", ha="center", fontsize=11)
    ax.text(12.3, 7.0, "$\\mathbf{W}_2$: 256×109", ha="center", fontsize=11)
    save(fig, "h2_13")


def h2_14():
    import classifiers
    rng = np.random.default_rng(11)
    centers = [(-1.6, 1.0), (1.5, 1.3), (0.1, -0.5), (2.3, -1.4)]
    X = np.vstack([rng.normal(c, 0.72, (30, 2)) for c in centers])
    y = np.repeat(np.arange(4), 30)
    col = [BLUE, ORANGE, AQUA, "#6a4ce2"]
    light = ListedColormap(["#d3e5fa", "#fddccb", "#ccf1ea", "#e1dbf9"])
    gx, gy = np.meshgrid(np.linspace(-4, 4.6, 230), np.linspace(-3.6, 3.7, 200))
    fig, axes = plt.subplots(2, 5, figsize=(13.2, 5.4))
    for ax, name in zip(axes.ravel(), ("KNN", "SVM-linear", "SVM-RBF", "LogisticRegression", "DecisionTree", "RandomForest", "ExtraTrees", "GaussianNB", "LDA", "MLP")):
        Z = classifiers.build(name).fit(X, y).predict(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
        ax.contourf(gx, gy, Z, levels=[-.5, .5, 1.5, 2.5, 3.5], cmap=light)
        for k, mk in enumerate("os^D"):
            ax.scatter(*X[y == k].T, s=13, c=col[k], marker=mk, edgecolor="white", linewidth=0.4)
        ax.set_title(NAME[name], fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True)
    fig.tight_layout(w_pad=0.6, h_pad=0.8)
    save(fig, "h2_14")


# =========================
# CHƯƠNG 3: THỰC NGHIỆM
# =========================
def h3_01():
    fig, ax = canvas(20, 8.6)
    box(ax, 0.2, 6.3, 4.2, 1.9, "Tập ảnh cố định\n109 người, 5.459 ảnh", *IO)
    box(ax, 5.4, 6.3, 4.2, 1.9, "RetinaFace: cắt mặt\n(làm một lần, lưu lại)", *ST)
    box(ax, 10.6, 6.3, 4.2, 1.9, "ArcFace + L2\nma trận 5.459 × 512", *ST)
    box(ax, 15.8, 6.3, 4.0, 1.9, "Chia phân tầng\nseed = 42", *ST)
    for a, b in ((4.4, 5.4), (9.6, 10.6), (14.8, 15.8)):
        arrow(ax, (a, 7.25), (b, 7.25))
    box(ax, 11.2, 3.7, 4.0, 1.5, "Chia một lần 80/20\n4.367 train / 1.092 test", *IO)
    box(ax, 15.8, 3.7, 4.0, 1.5, "5-fold trên\n5.459 ảnh", *IO)
    arrow(ax, (17.0, 6.3), (13.4, 5.2))
    arrow(ax, (17.8, 6.3), (17.8, 5.2))
    box(ax, 5.4, 3.7, 4.6, 1.5, "10 mô hình phân loại\n(cùng dữ liệu, cùng phép chia)", FILL3, ORANGE)
    arrow(ax, (11.2, 4.45), (10.0, 4.45))
    arrow(ax, (17.8, 3.7), (9.4, 3.72), rad=-0.18)
    outs = ("6 độ đo\ntrung bình ± ĐLC", "Tốc độ, FPS\nkích thước", "Phân loại\nca lỗi", "Tỉ lệ nhận nhầm\nngười lạ")
    for i, t in enumerate(outs):
        box(ax, 0.6 + i * 4.75, 0.3, 4.2, 1.5, t, *ST)
        arrow(ax, (7.4, 3.7), (2.7 + i * 4.75, 1.8))
    save(fig, "h3_01")


def h3_02():
    rows = [l.strip().split("/", 1)[0] for l in open(os.path.join(ALG, "subset_images.txt"), encoding="utf-8") if l.strip()]
    n = pd.Series(rows).value_counts().sort_values(ascending=False).to_numpy()
    fig, ax = plt.subplots(figsize=(9.5, 3.6))
    ax.bar(np.arange(len(n)) + 1, n, width=0.75, color=BLUE)
    ax.axhline(30, c=INK2, ls="--", lw=1)
    ax.text(110, 33, "30 ảnh", ha="right", fontsize=10, color=INK2)
    ax.set_xlabel("109 người, xếp theo số ảnh giảm dần")
    ax.set_ylabel("Số ảnh")
    ax.set_xlim(0, 110.5)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    save(fig, "h3_02")
    print("  số người có đúng 30 ảnh:", int((n == 30).sum()), "| nhiều nhất:", n[0], "| tổng:", n.sum())


def _metrics():
    return pd.read_csv(os.path.join(ALG, "metrics.csv"))


def h3_03():
    m = _metrics()
    cols = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "top3_accuracy", "cohen_kappa"]
    V = m[cols].to_numpy()
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ax.imshow(V, cmap=SEQ, vmin=0.3, vmax=1.0, aspect="auto")
    for i in range(V.shape[0]):
        for j in range(V.shape[1]):
            ax.text(j, i, vn(V[i, j]), ha="center", va="center", fontsize=10.5, color="white" if V[i, j] > 0.62 else INK)
    ax.set_xticks(range(6), ["Accuracy", "Precision", "Recall", "F1", "Top-3", "Kappa"])
    ax.set_yticks(range(10), [NAME[a] for a in m["algorithm"]])
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-.5, 6), minor=True)
    ax.set_yticks(np.arange(-.5, 10), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="minor", length=0)
    save(fig, "h3_03")


def _hgrid(ax):
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def h3_04():
    cv = pd.read_csv(os.path.join(ALG, "cv.csv")).sort_values("cv_f1_mean")
    top = cv[cv["algorithm"] != "DecisionTree"].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    for i, r in top.iterrows():
        c = BLUE if r["algorithm"] in DEMO else GRAY
        ax.errorbar(r["cv_f1_mean"], i, xerr=r["cv_f1_std"], fmt="o", ms=9, c=c, lw=2, capsize=4)
        ax.text(1.0, i, f"{vn(r['cv_f1_mean'])} ± {vn(r['cv_f1_std'])}", va="center", fontsize=10)
    ax.set_yticks(range(len(top)), [NAME[a] for a in top["algorithm"]])
    ax.set_xlim(0.89, 0.998)
    ax.set_xticks([0.90, 0.92, 0.94, 0.96, 0.98], ["0,90", "0,92", "0,94", "0,96", "0,98"])
    ax.set_xlabel("F1 macro, 5-fold (chấm: trung bình; vạch: ± độ lệch chuẩn). Decision Tree nằm ngoài khung: 0,3577 ± 0,0081")
    _hgrid(ax)
    save(fig, "h3_04")


def _confusion(algo, name):
    p = pd.read_csv(os.path.join(ALG, "predictions.csv"))
    p = p[p["algorithm"] == algo]
    lab = sorted(p["true"].unique(), key=str.lower)
    M = pd.crosstab(p["true"], p["pred"]).reindex(index=lab, columns=lab, fill_value=0).to_numpy(float)
    M = M / M.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    im = ax.imshow(M, cmap=SEQ, vmin=0, vmax=1, interpolation="nearest")
    off = np.argwhere((M > 0) & ~np.eye(len(lab), dtype=bool))
    ax.scatter(off[:, 1], off[:, 0], s=26, facecolor="none", edgecolor=ORANGE, lw=1.3)
    ax.set_xlabel("Người được dự đoán (109 người, theo bảng chữ cái)")
    ax.set_ylabel("Người thật")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03, ticks=[0, .25, .5, .75, 1])
    cb.ax.set_yticklabels(["0", "0,25", "0,5", "0,75", "1"])
    cb.outline.set_visible(False)
    save(fig, name)
    print(f"  {algo}: {len(off)} ô ngoài đường chéo, {int((p['true'] != p['pred']).sum())} mẫu sai")


def h3_05():
    _confusion("SVM-linear", "h3_05")


def h3_06():
    _confusion("KNN", "h3_06")


def h3_07():
    d = pd.read_csv(os.path.join("baocao", "so_lieu", "tham_so.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.7), sharey=False)
    for ax, algo, lab, used in ((axes[0], "KNN", "Số láng giềng K", 3), (axes[1], "SVM-linear", "Hệ số phạt C (thang log)", 1)):
        s = d[d["algorithm"] == algo]
        x = s["value"].to_numpy()
        ax.fill_between(x, s["f1_mean"] - s["f1_std"], s["f1_mean"] + s["f1_std"], color=BLUE, alpha=0.13, lw=0)
        ax.plot(x, s["f1_mean"], "-o", c=BLUE, lw=2, ms=7, markeredgecolor="white")
        u = s[s["value"] == used].iloc[0]
        ax.plot(u["value"], u["f1_mean"], "o", ms=12, mfc="none", mec=ORANGE, mew=2)
        if algo != "KNN":
            ax.set_xscale("log")
            ax.set_xticks(x, ["0,01", "0,1", "1", "10", "100"])
            ax.set_yticks([0, .2, .4, .6, .8, 1])
        else:
            ax.set_xticks(x.astype(int))
            ax.set_yticks([0.960, 0.965, 0.970, 0.975])
        ax.minorticks_off()
        ax.set_title(NAME[algo], fontsize=11.5)
        ax.set_xlabel(lab)
        ax.yaxis.grid(True, color=GRID)
        ax.yaxis.set_major_formatter(lambda v, _, d=3 if algo == "KNN" else 1: f"{v:.{d}f}".replace(".", ","))
    axes[0].set_ylabel("F1 macro (5-fold trên tập train)")
    fig.tight_layout(w_pad=2)
    save(fig, "h3_07")


def h3_08():
    F = {p: pd.read_csv(os.path.join("results", "scale", f"p{p}", "cv.csv")).set_index("algorithm")["cv_f1_mean"] for p in (109, 133, 261)}
    order = F[261].sort_values().index
    order = [a for a in order if a != "DecisionTree"]
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    cols = {109: "#9cc4f2", 133: BLUE, 261: "#0b3a75"}
    for i, a in enumerate(order):
        v = [F[p][a] * 100 for p in F]
        ax.plot([min(v), max(v)], [i, i], c="#d5d5d2", lw=3, zorder=1)
        for p, x in zip(F, v):
            ax.scatter(x, i, s=95 if p == 109 else 62 if p == 133 else 40, c=cols[p], edgecolor="white", zorder=2 + p / 1000, label=f"{p} người" if i == 0 else None)
        ax.text(99.0, i, vn(F[261][a] * 100, 1), va="center", fontsize=10)
    ax.text(99.0, len(order) - 0.35, "261 người", fontsize=9.5, color=INK2)
    ax.set_yticks(range(len(order)), [NAME[a] for a in order])
    ax.set_xlim(90.3, 98.9)
    ax.set_xlabel("F1 macro (%), 5-fold. Decision Tree nằm ngoài khung: 42,8 → 41,1 → 27,2")
    ax.legend(loc="lower right", frameon=False, ncol=3, bbox_to_anchor=(1.0, 1.0))
    _hgrid(ax)
    save(fig, "h3_08")


def h3_09():
    t = pd.read_csv(os.path.join(ALG, "timing.csv"))
    t["total"] = t["scores_ms"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.62})
    s = t.iloc[0]
    ax = axes[0]
    vals = [s["detect_ms"], s["embed_ms"], t["scores_ms"].max(), t["predict_ms"].max()]
    ax.barh(range(4)[::-1], vals, color=[ORANGE, GRAY, GRAY, GRAY], height=0.55)
    for y, v in zip(range(4)[::-1], vals):
        ax.text(v + 40, y, f"{vn(v, 0) if v > 100 else vn(v, 1)} ms", va="center", fontsize=10)
    ax.set_yticks(range(4)[::-1], ["Phát hiện (RetinaFace)", "Trích đặc trưng (ArcFace)", "Tính độ tin cậy,\nmô hình chậm nhất", "Dự đoán nhãn,\nmô hình chậm nhất"])
    ax.set_xlim(0, 3500)
    ax.set_xticks([0, 1000, 2000, 3000], ["0", "1.000", "2.000", "3.000"])
    ax.set_xlabel("ms mỗi ảnh")
    _hgrid(ax)
    ax = axes[1]
    d = t.sort_values("predict_ms", ascending=False).reset_index(drop=True)
    for i, r in d.iterrows():
        c = BLUE if r["algorithm"] in DEMO else GRAY
        ax.plot([r["predict_ms"], r["scores_ms"]], [i, i], c="#d5d5d2", lw=3, zorder=1)
        ax.scatter(r["predict_ms"], i, s=62, c=c, edgecolor="white", zorder=3)
        ax.scatter(r["scores_ms"], i, s=50, facecolor="white", edgecolor=c, lw=1.8, zorder=2)
    ax.scatter([], [], c=INK2, s=50, label="Dự đoán nhãn")
    ax.scatter([], [], facecolor="white", edgecolor=INK2, lw=1.8, s=50, label="Tính độ tin cậy")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    ax.set_xscale("log")
    ax.set_xticks([0.1, 1, 10, 100], ["0,1", "1", "10", "100"])
    ax.set_yticks(range(10), [NAME[a] for a in d["algorithm"]])
    ax.set_xlabel("ms mỗi vector (thang log)")
    _hgrid(ax)
    save(fig, "h3_09")


def h3_10():
    f = pd.read_csv(os.path.join(ALG, "failure_summary.csv")).set_index("algorithm")
    order = [a for a in _metrics()["algorithm"]][::-1]
    parts = [("n_misidentified", "Nhận nhầm người", BLUE), ("n_bad_crop", "Vùng mặt cắt hỏng", ORANGE), ("n_rejected_unknown", "Đúng người nhưng bị loại thành Unknown", AQUA)]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for i, a in enumerate(order):
        left, scale = 0, 1
        tot = sum(f.loc[a, k] for k, *_ in parts)
        if a == "DecisionTree":
            ax.text(1, i, f"ngoài khung: {tot} ca ({f.loc[a, 'n_misidentified']} nhận nhầm, {f.loc[a, 'n_bad_crop']} cắt hỏng)", va="center", fontsize=10, color=INK2)
            continue
        for k, lab, c in parts:
            v = f.loc[a, k]
            ax.barh(i, v, left=left, color=c, height=0.6, edgecolor="white", lw=1.5)
            if v >= 9:
                ax.text(left + v / 2, i, str(v), ha="center", va="center", fontsize=9.5, color="white" if c == BLUE else INK)
            left += v
        ax.text(left + 1.5, i, str(tot), va="center", fontsize=10)
    for _, lab, c in parts:
        ax.barh(0, 0, color=c, label=lab)
    ax.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(-0.12, 1.0), fontsize=10)
    ax.set_yticks(range(10), [NAME[a] for a in order])
    ax.set_xlim(0, 140)
    ax.set_xlabel("Số ca lỗi trên 1.092 ảnh kiểm thử")
    _hgrid(ax)
    save(fig, "h3_10")


def h3_11():
    o = pd.read_csv(os.path.join(ALG, "overlap.csv"))
    n9 = o["algos_wrong"].fillna("").map(lambda s: len([a for a in s.split(";") if a and a != "DecisionTree"]))
    c = n9.value_counts().reindex(range(10), fill_value=0)
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.bar(range(1, 10), c[1:], color=[GRAY] * 8 + [ORANGE], width=0.62)
    for i in range(1, 10):
        ax.text(i, c[i] + 0.8, str(c[i]), ha="center", fontsize=10.5)
    ax.set_xticks(range(1, 10))
    ax.set_xlabel(f"Số mô hình cùng nhận sai một ảnh (trong 9 mô hình, không tính Decision Tree). {c[0]} ảnh không mô hình nào sai")
    ax.set_ylabel("Số ảnh")
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    save(fig, "h3_11")
    print("  phân bố:", c.to_dict())


def _montage(files, name, cols, captions):
    from PIL import Image
    fig, axes = plt.subplots(int(np.ceil(len(files) / cols)), cols, figsize=(cols * 2.3, int(np.ceil(len(files) / cols)) * 2.0))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, f, (t, p, why) in zip(axes, files, captions):
        im = Image.open(os.path.join(ALG, "failures", f)).convert("RGB")
        ax.imshow(im.crop((0, 58, im.width, im.height)))
        ax.set_title(f"Thật: {t}\nDự đoán: {p}\n{why}", fontsize=8.3, loc="left", linespacing=1.35)
    fig.tight_layout(w_pad=1.2, h_pad=1.0)
    save(fig, name)


def h3_12():
    d = "_all_wrong/"
    _montage([d + f for f in sorted(os.listdir(os.path.join(ALG, "failures", "_all_wrong")))], "h3_12", 4, [
        ("Amber Heard", "Adriana Lima", "Hai người trông giống nhau"), ("Scarlett Johansson", "Adriana Lima", "Đầu nghiêng, trang điểm"),
        ("Zoe Saldana", "Ben Affleck", "Hóa trang nặng, mặt nghiêng"), ("Tom Hardy", "Chris Evans", "Thiếu sáng, đội mũ"),
        ("Robert De Niro", "Richard Harmon", "Hóa trang, vết máu"), ("Henry Cavil", "Lionel Messi", "Mặt nghiêng hẳn"), ("Megan Fox", "Brie Larson", "Cười lớn, nhắm mắt")])


def h3_13():
    _montage(["KNN/09_Brie_Larson_as_Richard_Harmon.jpg", "KNN/01_Tom_Hardy_as_Anne_Hathaway.jpg", "SVM-linear/20_Rihanna_as_Rihanna.jpg", "SVM-linear/06_Bill_Gates_as_Bill_Gates.jpg"],
             "h3_13", 4, [("Brie Larson", "Richard Harmon (KNN)", "Đeo kính che mắt"), ("Tom Hardy", "Anne Hathaway (KNN)", "Thiếu sáng, mặt nghiêng"),
                          ("Rihanna", "Unknown (SVM)", "Vùng mặt cắt hỏng"), ("Bill Gates", "Unknown (SVM)", "Đúng người, dưới ngưỡng")])


def h3_14():
    f = pd.read_csv(os.path.join(ALG, "impostor_eval.csv")).sort_values("far", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9.5, 4.1))
    ax.barh(range(10), f["far"] * 100, color=[BLUE if a in DEMO else GRAY for a in f["algorithm"]], height=0.6)
    for i, v in enumerate(f["far"] * 100):
        ax.text(v + 1, i, vn(v, 1) + "%", va="center", fontsize=10.5)
    ax.set_yticks(range(10), [NAME[a] for a in f["algorithm"]])
    ax.set_xlim(0, 110)
    ax.set_xlabel("Người lạ bị nhận thành người quen (%), 1.000 khuôn mặt lạ. Thấp hơn là tốt hơn; màu xanh: 2 mô hình demo")
    _hgrid(ax)
    save(fig, "h3_14")


# =========================
# CHƯƠNG 4: THIẾT KẾ HỆ THỐNG
# =========================
def _actor(ax, x, y, name):
    ax.add_patch(Circle((x, y + 0.95), 0.28, fc="white", ec=INK, lw=1.4))
    for a, b in (((x, y + 0.67), (x, y - 0.05)), ((x - 0.45, y + 0.42), (x + 0.45, y + 0.42)), ((x, y - 0.05), (x - 0.36, y - 0.65)), ((x, y - 0.05), (x + 0.36, y - 0.65))):
        ax.plot([a[0], b[0]], [a[1], b[1]], c=INK, lw=1.4)
    ax.text(x, y - 0.85, name, ha="center", va="top", fontsize=10.5)


def h4_01():
    fig, ax = canvas(20, 13.2)
    ax.add_patch(Rectangle((4.6, 0.4), 10.9, 12.4, fc="none", ec=GRAY, lw=1.3))
    ax.text(10.05, 12.4, "Hệ thống nhận diện mặt người trong ảnh", ha="center", va="center", fontsize=11, fontweight="bold")
    uc = {"UC1": (8.1, 11.2, "UC1. Chụp ảnh khuôn mặt"), "UC2": (8.1, 9.3, "UC2. Thêm người mới\nvào mô hình"), "UC3": (8.1, 7.2, "UC3. Nhận diện ảnh tải lên"),
          "UC4": (8.1, 5.2, "UC4. Nhận diện qua webcam"), "UC5": (8.1, 3.3, "UC5. Xem so sánh mô hình"), "UC6": (8.1, 1.4, "UC6. Huấn luyện, đánh giá\n10 mô hình")}
    inc = {"I1": (13.3, 9.9, "Phát hiện\nkhuôn mặt"), "I2": (13.3, 6.3, "Chọn mô hình\nphân loại")}
    for k, (x, y, t) in uc.items():
        ax.add_patch(Ellipse((x, y), 5.7, 1.45, fc=FILL, ec=BLUE, lw=1.2, zorder=2))
        ax.text(x, y, t, ha="center", va="center", fontsize=9.8, zorder=3)
    for k, (x, y, t) in inc.items():
        ax.add_patch(Ellipse((x, y), 3.4, 1.4, fc=FILL2, ec=GRAY, lw=1.2, zorder=2))
        ax.text(x, y, t, ha="center", va="center", fontsize=9.5, zorder=3)
    _actor(ax, 1.8, 7.4, "Người dùng")
    _actor(ax, 18.0, 2.4, "Người quản trị\n(nhóm phát triển)")
    for k in ("UC1", "UC2", "UC3", "UC4", "UC5"):
        ax.plot([2.45, uc[k][0] - 2.85], [7.6, uc[k][1]], c=INK2, lw=1, zorder=1)
    for k in ("UC5", "UC6"):
        ax.plot([17.5, uc[k][0] + 2.85], [2.4, uc[k][1]], c=INK2, lw=1, zorder=1)
    for a, b in (("UC1", "I1"), ("UC2", "I1"), ("UC3", "I1"), ("UC4", "I1"), ("UC3", "I2"), ("UC4", "I2")):
        x, y, _ = uc[a]
        arrow(ax, (x + 2.75, y + (0.15 if inc[b][1] > y else -0.15)), (inc[b][0] - 1.68, inc[b][1]), ls="--")
    ax.text(13.3, 11.4, "nét đứt: «include»", ha="center", fontsize=9.5, color=INK2)
    save(fig, "h4_01")


def h4_02():
    fig, ax = canvas(20, 13.0)
    layers = [(10.5, "TẦNG GIAO DIỆN\n(Streamlit)", ["Chụp ảnh\napp.py", "Nhận diện ảnh\napp.py", "Realtime\nrealtime_page.py", "So sánh\napp.py"]),
              (7.95, "TẦNG NGHIỆP VỤ", ["Nhận diện, vẽ kết quả\nrecognition.py", "Theo dõi nhiều mặt\nrealtime.py", "Thêm người\ntrain_person.py", "Huấn luyện\ntrain_model.py"]),
              (5.4, "TẦNG MÔ HÌNH", ["Phát hiện: RetinaFace,\nYuNet (face_pipeline.py)", "Đặc trưng: ArcFace\n(face_pipeline.py)", "10 bộ phân loại\nclassifiers.py", "KNN tự cài\nknn_func.py"]),
              (2.85, "TẦNG DỮ LIỆU", ["Ảnh gốc\ndataset/", "Mặt, vector đã tính\noutput/faces, embeddings", "Tệp mô hình\noutput/model_ArcFace_*", "Kết quả đo\nresults/"])]
    for y, t, items in layers:
        ax.add_patch(FancyBboxPatch((0.1, y - 0.2), 19.8, 2.1, boxstyle="round,pad=0,rounding_size=0.15", fc=FILL2, ec=GRAY, lw=1))
        ax.text(1.75, y + 0.85, t, ha="center", va="center", fontsize=9.6, fontweight="bold")
        for i, s in enumerate(items):
            box(ax, 3.5 + i * 4.1, y + 0.05, 3.85, 1.6, s, "white", BLUE, 9.3)
        if y > 3:
            arrow(ax, (11.6, y - 0.2), (11.6, y - 0.65))
    box(ax, 3.5, 0.3, 7.7, 1.5, "Tùy chọn: PostgreSQL + pgvector\n(vector_db.py, chỉ phục vụ KNN)", "white", GRAY, 9.5, ls="--")
    box(ax, 11.95, 0.3, 7.95, 1.5, "Đánh giá: benchmark.py, eval_impostors_algos.py,\nplot_results.py", "white", GRAY, 9.5, ls="--")
    arrow(ax, (7.35, 2.65), (7.35, 1.8), ls="--", style="<|-|>")
    arrow(ax, (15.9, 1.8), (15.9, 2.65), ls="--")
    save(fig, "h4_02")


def h4_03():
    fig, ax = canvas(20, 11.0)
    ax.set_ylim(1.8, 11.0)
    box(ax, 0.2, 9.0, 4.3, 1.6, "Nhập tên, chụp ảnh\ntừ webcam", *IO)
    box(ax, 5.6, 9.0, 4.3, 1.6, "RetinaFace phát hiện,\ncăn chỉnh khuôn mặt", *ST)
    diamond(ax, 13.0, 9.8, 3.8, 2.1, "Có khuôn\nmặt?")
    box(ax, 15.9, 9.0, 4.0, 1.6, "Lưu mặt lớn nhất vào\ndataset/<Tên>/", *ST)
    arrow(ax, (4.5, 9.8), (5.6, 9.8))
    arrow(ax, (9.9, 9.8), (11.1, 9.8))
    arrow(ax, (14.9, 9.8), (15.9, 9.8), "Có", dy=0.3)
    ax.plot([13.0, 13.0, 2.35], [8.75, 8.1, 8.1], c=INK2, lw=1.2)
    arrow(ax, (2.35, 8.1), (2.35, 9.0))
    ax.text(7.9, 8.38, "Không: báo lỗi, chụp lại", ha="center", fontsize=9.5, color=INK2)
    box(ax, 15.9, 6.0, 4.0, 1.6, "Bấm “Train người này”\n(tiến trình nền)", *IO)
    arrow(ax, (17.9, 9.0), (17.9, 7.6))
    box(ax, 10.6, 6.0, 4.2, 1.6, "Trích vector ArcFace\ncho riêng ảnh mới", *ST)
    box(ax, 5.3, 6.0, 4.2, 1.6, "Huấn luyện lại SVM tuyến\ntính và KNN trên mọi ảnh", *ST)
    box(ax, 0.2, 6.0, 4.0, 1.6, "Lưu mô hình với\nngưỡng Unknown tạm", *ST)
    for a, b in ((15.9, 14.8), (10.6, 9.5), (5.3, 4.2)):
        arrow(ax, (a, 6.8), (b, 6.8))
    box(ax, 0.2, 3.1, 4.0, 1.6, "Nhận diện được\nngười mới", FILL3, ORANGE)
    arrow(ax, (2.2, 6.0), (2.2, 4.7))
    box(ax, 5.3, 3.1, 6.6, 1.6, "Tính lại ngưỡng Unknown bằng\ndự đoán ngoài mẫu (5-fold)", *ST)
    arrow(ax, (4.2, 3.9), (5.3, 3.9))
    box(ax, 13.0, 3.1, 6.9, 1.6, "Thay ngưỡng tạm bằng ngưỡng mới,\nhoàn tất", FILL3, ORANGE)
    arrow(ax, (11.9, 3.9), (13.0, 3.9))
    ax.text(10, 2.2, "Lần chạy gần nhất: 9 ảnh mới, 135 người, 9.072 ảnh; dùng được sau 34 giây, xong ngưỡng mới sau 576 giây", ha="center", fontsize=9.8, color=INK2)
    save(fig, "h4_03")


def h4_04():
    fig, ax = canvas(20, 12.6)
    names = ["Người dùng", "Giao diện\napp.py", "face_pipeline\ndetect_faces", "recognition\npredict_name_…", "face_pipeline\nembed_face", "classifiers\n(SVM / KNN)"]
    xs = [1.5, 4.9, 8.4, 12.2, 15.6, 18.6]
    for x, n in zip(xs, names):
        box(ax, x - 1.4, 11.2, 2.8, 1.25, n, *(IO if x == 1.5 else ST), size=8.8)
        ax.plot([x, x], [0.3, 11.2], c=GRAY, ls="--", lw=1, zorder=0)

    def msg(y, a, b, t, ret=False):
        arrow(ax, (xs[a], y), (xs[b], y), ls="--" if ret else "-")
        ax.text((xs[a] + xs[b]) / 2, y + 0.25, t, ha="center", fontsize=9, bbox=dict(fc="white", ec="none", pad=0.6), zorder=4)
    msg(10.4, 0, 1, "1. Chọn mô hình, tải ảnh")
    msg(9.5, 1, 2, "2. detect_faces(ảnh)")
    msg(8.6, 2, 1, "3. Các khuôn mặt + khung", True)
    ax.add_patch(Rectangle((3.3, 2.35), 16.5, 5.75, fc="none", ec=ORANGE, lw=1.2))
    ax.text(19.6, 7.78, "Lặp với từng khuôn mặt", fontsize=9, color=INK2, va="center", ha="right", bbox=dict(fc="white", ec="none", pad=0.6), zorder=4)
    msg(7.1, 1, 3, "4. predict_name_with_algo(mặt, mô hình, thông tin)")
    msg(6.2, 3, 4, "5. embed_face")
    msg(5.4, 4, 3, "6. Vector 512 chiều", True)
    msg(4.6, 3, 5, "7. predict và scores")
    msg(3.75, 5, 3, "8. Tên, độ tin cậy", True)
    msg(2.75, 3, 1, "9. Tên, hoặc Unknown nếu độ tin cậy dưới ngưỡng", True)
    msg(1.2, 1, 0, "10. Ảnh có khung, tên", True)
    save(fig, "h4_04")


def h4_05():
    fig, ax = canvas(20, 10.2)
    for y, h, t, c in ((7.1, 3.0, "LUỒNG VIDEO", GRAY), (3.5, 3.2, "LUỒNG PHÁT HIỆN VÀ THEO DÕI", BLUE), (0.1, 3.0, "LUỒNG NHẬN DIỆN", ORANGE)):
        ax.add_patch(Rectangle((0.1, y), 19.8, h, fc="none", ec=c, ls="--", lw=1.1))
        ax.text(0.3, y + h - 0.3, t, fontsize=9.5, color=INK2, va="center")
    box(ax, 0.5, 7.4, 4.0, 1.7, "Webcam trình duyệt\n(WebRTC)", *IO)
    box(ax, 6.0, 7.4, 4.6, 1.7, "Giữ khung hình mới nhất,\nbỏ khung cũ", *IO)
    box(ax, 12.0, 7.4, 7.5, 1.7, "Vẽ khung và nhãn mới nhất lên hình,\ntrả hình ngay, không chờ nhận diện", *IO)
    arrow(ax, (4.5, 8.25), (6.0, 8.25))
    arrow(ax, (10.6, 8.25), (12.0, 8.25))
    box(ax, 6.0, 3.9, 4.6, 1.7, "YuNet phát hiện mặt\n(ảnh thu về rộng 640)", *ST)
    box(ax, 12.0, 3.9, 3.5, 1.7, "Ghép với mặt cũ\ntheo IoU ≥ 0,3", *ST)
    box(ax, 16.4, 3.9, 3.1, 1.7, "Kết quả\nmới nhất", *ST)
    arrow(ax, (8.3, 7.4), (8.3, 5.6))
    arrow(ax, (10.6, 4.75), (12.0, 4.75))
    arrow(ax, (15.5, 4.75), (16.4, 4.75))
    arrow(ax, (17.95, 5.6), (17.95, 7.4))
    box(ax, 9.9, 0.45, 5.0, 1.7, "ArcFace → phân loại\n(mặt mới hoặc đến hạn 1,5 giây)", FILL3, ORANGE)
    box(ax, 3.2, 0.45, 5.2, 1.7, "Bỏ phiếu 5 kết quả gần nhất,\ncần ≥ 2 phiếu cùng tên", FILL3, ORANGE)
    arrow(ax, (13.7, 3.9), (12.9, 2.15))
    arrow(ax, (9.9, 1.3), (8.4, 1.3))
    ax.plot([5.8, 5.8, 13.0], [2.15, 3.2, 3.2], c=INK2, lw=1.2)
    arrow(ax, (13.0, 3.2), (13.0, 3.9))
    save(fig, "h4_05")


def h4_06():
    fig, ax = canvas(20, 10.8)

    def cls(x, y, w, name, attrs, meths, edge=BLUE):
        hh = 0.75 + 0.48 * (len(attrs) + len(meths)) + 0.5
        ax.add_patch(Rectangle((x, y - hh), w, hh, fc="white", ec=edge, lw=1.2, zorder=2))
        ax.add_patch(Rectangle((x, y - 0.75), w, 0.75, fc=FILL, ec=edge, lw=1.2, zorder=2))
        ax.text(x + w / 2, y - 0.38, name, ha="center", va="center", fontsize=9.8, fontweight="bold", zorder=3)
        yy = y - 1.05
        for a in attrs:
            ax.text(x + 0.2, yy, a, fontsize=8.8, va="center", zorder=3)
            yy -= 0.48
        ax.plot([x, x + w], [yy + 0.2, yy + 0.2], c=edge, lw=0.8, zorder=3)
        yy -= 0.08
        for m in meths:
            ax.text(x + 0.2, yy, m, fontsize=8.8, va="center", zorder=3)
            yy -= 0.48
        return y - hh
    cls(6.6, 10.6, 6.6, "classifiers (mô-đun)", ["_BUILDERS: 10 mô hình"], ["build(name)", "scores(model, X)", "save(model, path, meta)", "load(path) → (model, meta)"])
    cls(0.1, 5.9, 5.6, "KNN (knn_func.py)", ["K, X_train, y_train, threshold"], ["fit(X, y)", "kneighbors(x)", "predict(X)"])
    cls(6.6, 5.9, 6.0, "KNNClassifier", ["k, knn, classes_"], ["fit(X, y)", "predict(X)", "scores(X)"])
    cls(13.4, 5.9, 6.5, "9 lớp của scikit-learn", ["SVC (2), LogisticRegression, …"], ["fit(X, y)", "predict(X)", "decision_function / predict_proba"], GRAY)
    arrow(ax, (8.9, 6.95), (9.4, 5.9), "tạo", dx=0.45, dy=0)
    arrow(ax, (12.2, 6.95), (15.6, 5.9), "tạo", dx=0.6, dy=0.1)
    arrow(ax, (6.6, 4.4), (5.7, 4.4), "dùng", dy=0.28)
    cls(0.1, 2.3 + 0.0, 6.0, "RealtimeRecognizer", [], ["submit(frame), latest()", "start(), stop()"])
    cls(7.0, 2.3, 5.6, "Tracker", ["tracks"], ["update(detections, now)"])
    cls(13.4, 2.3, 6.5, "Track", ["id, box, votes, confidence"], ["label(min_votes)"])
    arrow(ax, (6.1, 1.3), (7.0, 1.3))
    arrow(ax, (12.6, 1.3), (13.4, 1.3), "1..n", dy=0.28)
    save(fig, "h4_06")


def h4_07():
    fig, ax = canvas(20, 8.4)

    def tbl(x, y, w, name, rows):
        h = 0.75 + 0.55 * len(rows) + 0.1
        ax.add_patch(Rectangle((x, y - h), w, h, fc="white", ec=BLUE, lw=1.2))
        ax.add_patch(Rectangle((x, y - 0.75), w, 0.75, fc=FILL, ec=BLUE, lw=1.2))
        ax.text(x + w / 2, y - 0.38, name, ha="center", va="center", fontsize=10, fontweight="bold")
        for i, r in enumerate(rows):
            ax.text(x + 0.2, y - 1.08 - 0.55 * i, r, va="center", fontsize=9.2)
    tbl(0.2, 8.1, 4.7, "persons", ["id (PK)", "name (duy nhất)"])
    tbl(7.2, 8.1, 5.2, "faces", ["id (PK)", "person_id (FK)", "image_key (duy nhất)", "detected", "confidence"])
    tbl(14.7, 8.1, 5.1, "emb_arcface", ["face_id (PK, FK)", "embedding: vector(512)"])
    tbl(0.2, 3.4, 5.6, "model_meta", ["model_name (PK)", "k", "threshold", "pipeline_fingerprint"])
    tbl(7.2, 3.4, 5.2, "impostors", ["id (PK)", "image_key (duy nhất)", "confidence"])
    tbl(14.7, 3.4, 5.1, "imp_arcface", ["vector của người lạ"])
    arrow(ax, (4.9, 7.0), (7.2, 7.0), "1 — n", dy=0.28, style="-")
    arrow(ax, (12.4, 7.0), (14.7, 7.0), "1 — 1", dy=0.28, style="-")
    arrow(ax, (12.4, 2.6), (14.7, 2.6), "1 — 1", dy=0.28, style="-")
    save(fig, "h4_07")


if __name__ == "__main__":
    want = sys.argv[1:] or [k for k in list(globals()) if k.startswith(("h2_", "h3_", "h4_"))]
    for k in want:
        try:
            globals()[k]()
            print("ok", k, flush=True)
        except Exception as e:
            print("LỖI", k, repr(e), flush=True)
