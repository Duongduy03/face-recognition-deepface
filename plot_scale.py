"""Biểu đồ 10 thuật toán khi số người tăng, từ results/scale/ (benchmark.py --list và eval_scale_strangers.py).

    python plot_scale.py      # -> results/scale/scale_comparison.png
"""
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SCALE_DIR = os.path.join("results", "scale")
SHADES = ["#7cadea", "#2a78d6", "#0f3d73"]     # một màu, nhạt -> đậm theo số người (đã kiểm bằng validate_palette.js)
TEXT, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
OFF_SCALE = "DecisionTree"                     # thấp hơn hẳn 9 thuật toán còn lại: ghi số thay vì kéo giãn trục


def main():
    levels = sorted(int(os.path.basename(d)[1:]) for d in glob.glob(os.path.join(SCALE_DIR, "p*")))
    f1 = pd.DataFrame({n: pd.read_csv(os.path.join(SCALE_DIR, f"p{n}", "cv.csv")).set_index("algorithm")["cv_f1_mean"]
                       for n in levels}) * 100
    far = pd.read_csv(os.path.join(SCALE_DIR, "strangers.csv")).pivot(index="algorithm", columns="people", values="far") * 100
    order = list(f1[levels[-1]].sort_values(ascending=False).index)     # tốt nhất ở mức đông nhất nằm trên cùng
    ys = {name: i for i, name in enumerate(order)}

    plt.rcParams.update({"font.size": 11, "text.color": TEXT, "axes.labelcolor": TEXT, "ytick.color": TEXT,
                         "xtick.color": MUTED})
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 6.4), sharey=True, gridspec_kw={"wspace": 0.2})

    for ax, table, skip, title in [
        (left, f1, {OFF_SCALE}, "F1 macro (%), 5-fold: càng cao càng tốt"),
        (right, far, set(), "Người lạ bị nhận thành người quen (%): càng thấp càng tốt"),
    ]:
        for name, y in ys.items():
            if name in skip:
                continue
            values = [table.loc[name, n] for n in levels]
            ax.plot([min(values), max(values)], [y, y], color=GRID, lw=3, zorder=1)
            for n, v, color, size in zip(levels, values, SHADES, [110, 80, 52]):
                # chấm nhỏ dần để ba mức trùng giá trị vẫn nhìn thấy cả ba
                ax.scatter(v, y, s=size, color=color, edgecolor="white", linewidth=1, zorder=2 + levels.index(n),
                           label=f"{n} người" if y == 0 and ax is left else None)
        # số của mức đông nhất nằm thành cột riêng bên phải: đặt cạnh chấm thì dễ đọc nhầm sang chấm của mức khác
        for name, y in ys.items():
            if name not in skip:
                ax.text(1.02, y, f"{table.loc[name, levels[-1]]:.1f}", transform=ax.get_yaxis_transform(),
                        va="center", ha="left", fontsize=9.5)
        ax.text(1.02, -0.85, f"{levels[-1]} người", transform=ax.get_yaxis_transform(), va="center", fontsize=9,
                color=MUTED)
        ax.set_title(title, fontsize=11, loc="left")
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(length=0)
        ax.margins(x=0.09)

    left.set_yticks(range(len(order)), order)
    left.invert_yaxis()
    if OFF_SCALE in ys:
        text = "ngoài thang đo: " + " → ".join(f"{f1.loc[OFF_SCALE, n]:.0f}" for n in levels)
        left.text(0.02, ys[OFF_SCALE], text, transform=left.get_yaxis_transform(), va="center", fontsize=9, color=MUTED)
    fig.legend(loc="upper left", ncol=len(levels), frameon=False, bbox_to_anchor=(0.12, 0.995))
    out = os.path.join(SCALE_DIR, "scale_comparison.png")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
