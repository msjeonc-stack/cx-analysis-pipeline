"""README 그림 2장을 results/의 집계표로 그린다. 실행: python src/make_figures.py"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
INSTALLED = {f.name for f in font_manager.fontManager.ttflist}
FONT = next((f for f in ("Malgun Gothic", "AppleGothic", "NanumGothic") if f in INSTALLED), "sans-serif")
plt.rcParams.update({"font.family": FONT, "axes.unicode_minus": False, "font.size": 11})
INK, MUTED, BLUE, GRAY = "#191919", "#666666", "#257de0", "#c9c9c9"


def wilson(k, n, z=1.959964):
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return 100 * p, 100 * (c - h), 100 * (c + h)


def clean(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRAY)
    ax.tick_params(length=0, colors=MUTED)


def validation():
    d = pd.read_csv(ROOT / "results/validation_summary.csv")
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=160)
    for i, r in enumerate(d.itertuples()):
        p, lo, hi = wilson(r.n_match, r.n_assigned)
        verdict = "사용 가능" if p >= 75 and lo >= 70 else "조건부" if p >= 70 else "미달"
        y = len(d) - 1 - i
        ax.plot([lo, hi], [y, y], color=BLUE, lw=2, solid_capstyle="round")
        ax.plot(p, y, "o", ms=10, color=BLUE, mec="white", mew=2)
        ax.text(p, y + 0.2, f"{p:.1f}%", ha="center", va="bottom", color=INK, fontweight="bold")
        ax.text(95.5, y, f"{verdict}\n({r.n_match}/{r.n_assigned}건)", va="center", color=INK, fontsize=10)
    for x, t in ((70, "하한 기준 70%"), (75, "일치율 기준 75%")):
        ax.axvline(x, color=GRAY, lw=1, ls="--", zorder=0)
        ax.text(x, len(d) - 0.35, t, ha="right" if x == 70 else "left", color=MUTED, fontsize=9)
    ax.set_yticks(range(len(d)), d.dataset[::-1])
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_xlim(55, 95)
    ax.set_ylim(-0.5, len(d) - 0.1)
    ax.set_xlabel("코드 일치율(%)과 95% 구간, 코드가 배정된 통화 기준", color=MUTED)
    clean(ax)
    fig.suptitle("점수만 보면 다산콜센터가 가장 높다", x=0.02, ha="left", fontsize=15, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 0.97, 0.97))
    fig.savefig(ROOT / "assets/validation.png", facecolor="white")


def composition():
    d = pd.read_csv(ROOT / "results/composition.csv")
    share = 100 * d["시스템 업무"] / d["n"]
    names = ["학습에 쓴 상담 통화", "시험에 쓴 다산콜센터 통화(일치율 84.8%)"]
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=130)
    for y, v, name in zip((1, 0), share, names):
        ax.barh(y, 100, 0.42, color="#eceef0")
        ax.barh(y, v, 0.42, color="#2a78d6")
        ax.text(0, y + 0.33, name, color="#1f2328", fontsize=17)
        ax.text(100, y + 0.33, f"{v:.1f}" if v else "0", ha="right", color="#1f2328", fontsize=17, fontweight="bold")
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.35, 1.6)
    ax.axis("off")
    fig.text(0.04, 0.93, "시스템 업무 문의가 차지하는 비중(%)", fontsize=19, fontweight="bold", color="#1f2328", va="center")
    fig.subplots_adjust(left=0.06, right=0.96, top=0.82, bottom=0.14)
    fig.savefig(ROOT / "assets/hero.png", facecolor="white")


if __name__ == "__main__":
    validation()
    composition()
