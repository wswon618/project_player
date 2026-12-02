"""Charts for QUESTION_EVAL_METRICS.md. Edit the SETTINGS block to change colours, text and sizes.

  # from run folders (computes the metrics with eval_metrics, no LLM calls)
  python -m detective_eig.analysis.plot_eval --runs logs_detective/full_v1cfg_g1 ... --label "32B" --out figures/eval_32b
  # or from a metrics JSON written by:  python -m detective_eig.analysis.eval_metrics ... > m.json
  python -m detective_eig.analysis.plot_eval --metrics m.json --label "32B" --out figures/eval_32b

Writes <out>_calibration.png (correction: calibration) and <out>_discrimination.png (prediction: discrimination).
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

# ----------------------------------------------------------------------------- SETTINGS (edit freely)
COLORS = {
    "actual": "#257de0",     # blue: what actually happened / correct
    "gap": "#f47230",        # orange: overconfidence gap / wrong direction
    "reference": "#9c9c9c",  # grey: what the detective claimed / predicted
    "ink": "#191919",        # main text
    "quiet": "#666666",      # secondary text
    "grid": "#e6e6e6",
}
FONT_FILES = [  # first file found is used (needs Hangul); add your own path here
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    "/data/UOS-FootballDataAnalytics-Tutorial/.venv-hw3/lib/python3.10/site-packages/koreanize_matplotlib/fonts/NanumGothic.ttf",
]
FIG_CALIBRATION = (6.2, 8.6)   # inches (width, height): tall
FIG_DISCRIMINATION = (6.8, 7.6)
DPI = 160

TEXT = {
    "cal_title": "탐정의 확신과 실제 진범 가설 비율의 차이",
    "cal_subtitle": "{label} 외부 탐정, 모든 턴·모든 가설 ({n:,}개)",
    "cal_xlabel": "탐정이 가설에 준 확률 구간",
    "cal_ylabel": "그 구간 가설 중 실제 진범 가설의 비율",
    "cal_actual": "실제로 맞은 비율",
    "cal_gap": "확신과의 차이 (과신)",
    "cal_claimed": "탐정이 말한 확신 (구간 중간값)",
    "dis_title": "진범 가설이 실제 답을 더 잘 예측하지 못한다",
    "dis_subtitle": "{label} 외부 탐정 · 실제 답이 예측한 답변 유형에 맞은 질문 {n}개 (크기 = 겹친 질문 수)",
    "dis_xlabel": "다른 가설들이 실제 답에 준 확률 (평균)",
    "dis_ylabel": "진범 가설이 실제 답에 준 확률",
    "dis_above": "진범 가설이 더 잘 예측",
    "dis_below": "진범 가설이 더 못 예측",
    "dis_diag": "같게 예측 (구분 불가)",
    "dis_better": "더 잘 예측",
    "dis_tie": "같게 예측",
    "dis_worse": "더 못 예측",
}
# ----------------------------------------------------------------------------- end of SETTINGS


def _font() -> None:
    for f in FONT_FILES + glob.glob("/usr/share/fonts/**/*Nanum*Gothic*.ttf", recursive=True):
        if os.path.exists(f):
            for g in glob.glob(os.path.join(os.path.dirname(f), "*.ttf")):  # regular + bold of the same family
                font_manager.fontManager.addfont(g)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
            break
    plt.rcParams["axes.unicode_minus"] = False


def _style(ax) -> None:
    ax.grid(axis="y", color=COLORS["grid"], zorder=0)
    for k in ("top", "right", "left"):
        ax.spines[k].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(length=0, colors=COLORS["quiet"])


def plot_calibration(m: dict, label: str, path: str) -> None:
    rel = m["consistency"]["reliability"]
    bins = list(rel)                                   # "0-20%", ...
    stated = [int(b.split("-")[0]) + 10 for b in bins]  # bin midpoints
    actual = [round(rel[b]["truth_pct"]) for b in bins]
    n = [rel[b]["n"] for b in bins]
    fig, ax = plt.subplots(figsize=FIG_CALIBRATION, dpi=DPI)
    w = 0.62
    for i, (s, a) in enumerate(zip(stated, actual)):
        ax.bar(i, a, w, color=COLORS["actual"], zorder=3)
        if s > a:
            ax.bar(i, s - a, w, bottom=a, color=COLORS["gap"], alpha=0.85, zorder=3, edgecolor="white", linewidth=2)
        ax.plot([i - w / 2, i + w / 2], [s, s], color=COLORS["ink"], lw=2, zorder=4)
        inside = a > 8
        ax.text(i, a / 2 if inside else a + 1.2, f"{a}%", ha="center", va="center" if inside else "bottom",
                color="white" if inside else COLORS["ink"], fontsize=12, fontweight="bold", zorder=5)
        if s - a >= 8:
            ax.text(i, a + (s - a) / 2, f"차이\n{s - a}%p", ha="center", va="center", color="white", fontsize=10.5, zorder=5)
        ax.text(i, max(s, a) + 1.8, f"확신 {s}%", ha="center", va="bottom", color=COLORS["ink"], fontsize=10, zorder=5)
        ax.text(i, -5.5, f"가설 {n[i]:,}개", ha="center", va="top", color=COLORS["quiet"], fontsize=9)
    ax.set_xticks(range(len(bins)))
    ax.set_xticklabels([b.replace("-", "~") for b in bins], fontsize=11, color=COLORS["ink"])
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 20))
    ax.set_yticklabels([f"{v}%" for v in range(0, 101, 20)])
    _style(ax)
    ax.set_xlabel(TEXT["cal_xlabel"], fontsize=11, color=COLORS["ink"], labelpad=34)
    ax.set_ylabel(TEXT["cal_ylabel"], fontsize=11, color=COLORS["ink"])
    fig.text(0.07, 0.965, TEXT["cal_title"], fontsize=17, fontweight="bold", color=COLORS["ink"], va="top")
    fig.text(0.07, 0.925, TEXT["cal_subtitle"].format(label=label, n=sum(n)), fontsize=10.5, color=COLORS["quiet"], va="top")
    ax.legend(handles=[Patch(color=COLORS["actual"], label=TEXT["cal_actual"]),
                       Patch(color=COLORS["gap"], alpha=0.85, label=TEXT["cal_gap"]),
                       Line2D([0], [0], color=COLORS["ink"], lw=2, label=TEXT["cal_claimed"])],
              loc="upper left", frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def plot_discrimination(m: dict, label: str, path: str) -> None:
    """One dot per question whose answer matched a predicted answer type: the probability the other hypotheses
    (x) and the true-killer hypotheses (y) gave to the actual answer. Identical points are merged; size = count."""
    import collections
    c = m["consistency"]
    pts = collections.Counter(tuple(p) for p in c["discrimination_points_others_truth"])
    better, worse, tie = c["discrimination_better_worse_tie"]
    fig, ax = plt.subplots(figsize=FIG_DISCRIMINATION, dpi=DPI)
    ax.plot([0, 1], [0, 1], color=COLORS["ink"], lw=1.2, ls="--", zorder=2)
    for (x, y), k in pts.items():
        col = COLORS["actual"] if y > x + 0.005 else (COLORS["gap"] if y < x - 0.005 else COLORS["reference"])
        ax.scatter(x, y, s=28 + 22 * k, color=col, alpha=0.75, edgecolors="white", linewidths=1, zorder=3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.grid(color=COLORS["grid"], zorder=0)
    for k in ("top", "right"):
        ax.spines[k].set_visible(False)
    for k in ("left", "bottom"):
        ax.spines[k].set_color("#bbbbbb")
    ax.tick_params(length=0, colors=COLORS["quiet"])
    ax.set_xlabel(TEXT["dis_xlabel"], fontsize=11, color=COLORS["ink"])
    ax.set_ylabel(TEXT["dis_ylabel"], fontsize=11, color=COLORS["ink"])
    ax.text(0.04, 0.95, TEXT["dis_above"], transform=ax.transAxes, fontsize=10, color=COLORS["actual"], va="top")
    ax.text(0.96, 0.05, TEXT["dis_below"], transform=ax.transAxes, fontsize=10, color=COLORS["gap"], ha="right")
    ax.text(0.3, 0.34, TEXT["dis_diag"], transform=ax.transAxes, fontsize=10, color=COLORS["quiet"], rotation=45,
            ha="center", va="center")
    n = better + worse + tie
    fig.text(0.07, 0.97, TEXT["dis_title"], fontsize=16, fontweight="bold", color=COLORS["ink"], va="top")
    fig.text(0.07, 0.925, TEXT["dis_subtitle"].format(label=label, n=n), fontsize=10.5, color=COLORS["quiet"], va="top")
    ax.legend(handles=[Line2D([0], [0], marker="o", ls="", color=COLORS["actual"], label=f"{TEXT['dis_better']} {better}"),
                       Line2D([0], [0], marker="o", ls="", color=COLORS["reference"], label=f"{TEXT['dis_tie']} {tie}"),
                       Line2D([0], [0], marker="o", ls="", color=COLORS["gap"], label=f"{TEXT['dis_worse']} {worse}")],
              loc="upper left", bbox_to_anchor=(0.0, 0.88), frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--metrics")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", required=True, help="path prefix, e.g. figures/eval_32b")
    a = ap.parse_args()
    if a.metrics:
        m = json.load(open(a.metrics))
    else:
        from .eval_metrics import load_games, metrics
        m = metrics(load_games(a.runs))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    _font()
    plot_calibration(m, a.label, a.out + "_calibration.png")
    plot_discrimination(m, a.label, a.out + "_discrimination.png")
    print("wrote", a.out + "_calibration.png", a.out + "_discrimination.png")


if __name__ == "__main__":
    main()
