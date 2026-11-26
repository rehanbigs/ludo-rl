"""Build the README figures from the small data files in docs/data/.

    python scripts/make_figures.py          # -> docs/img/training_curves.png, docs/img/results_vs_m2.png

docs/data/curves.json   eval-vs-heuristic history of the main runs (export with --export RUN ...)
docs/data/results.json  final 2000-game results on the reference engine

    python scripts/make_figures.py --export runs/long_h256 runs/long_h512x3 runs/td_pilot
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA, IMG = ROOT / "docs" / "data", ROOT / "docs" / "img"

# One accent per chart, taken from the board (the red player's pieces), on the thing that
# matters; everything else in neutral steps, told apart by direct labels and line style.
ACCENT = "#c4412f"                      # 5.1:1 on white
NEUTRALS = [("#5f5f5f", (0, (6, 3))), ("#9a9a9a", (0, (1.5, 2.5)))]
TEXT, TEXT2, GRID = "#191919", "#666666", "#ececec"


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.xaxis.label.set_color(TEXT2)
    ax.yaxis.label.set_color(TEXT2)


def export(runs):
    out = {}
    for run in map(Path, runs):
        rows = [json.loads(x) for x in (run / "metrics.jsonl").read_text().splitlines() if x.strip()]
        out[run.name] = {
            "kind": "td" if "loss" in rows[-1] and "kl" not in rows[-1] else "ppo",
            "minutes": round(rows[-1]["time"] / 60),
            "points": [[r["learner_steps"], r["eval/heuristic"]] for r in rows if "eval/heuristic" in r],
        }
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "curves.json").write_text(json.dumps(out, indent=1))
    print("wrote", DATA / "curves.json")


def training_curves():
    curves = json.loads((DATA / "curves.json").read_text())
    labels = {"long_h256": "PPO 256x2 (final model)", "long_h512x3": "PPO 512x3",
              "td_pilot": "TD(λ) value learning"}
    final = json.loads((DATA / "results.json").read_text())["final_run"]
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)
    style(ax)
    others = iter(NEUTRALS)
    ends = []
    for name in sorted(curves, key=lambda n: n == final):       # accent drawn last, on top
        c = curves[name]
        xs = [p[0] / 1e6 for p in c["points"]]
        ys = [100 * p[1] for p in c["points"]]
        if name == final:
            color, ls, lw = ACCENT, "-", 2.4
        else:
            color, ls = next(others)
            lw = 1.6
        ax.plot(xs, ys, color=color, lw=lw, ls=ls, label=labels.get(name, name), solid_capstyle="round",
                zorder=3 if name == final else 2)
        ax.plot(xs[-1], ys[-1], "o", ms=7, color=color, mec="white", mew=2, zorder=4)
        ends.append([ys[-1], xs[-1], ys[-1], labels.get(name, name).split(" (")[0], name == final])
    # spread end labels at least 2.6 points apart, the final model's label on top
    ends.sort(key=lambda e: (e[0], e[4]))
    for i in range(1, len(ends)):
        if ends[i][2] - ends[i - 1][2] < 2.6:
            ends[i][2] = ends[i - 1][2] + 2.6
    for y, x, ly, text, is_final in ends:
        ax.annotate(f"{text}  {y:.1f}%", (x, y), xytext=(x + 8, ly), textcoords="data", va="center",
                    fontsize=8.5, color=TEXT, fontweight="medium" if is_final else "normal",
                    arrowprops=dict(arrowstyle="-", color="#c9c9c9", lw=0.8) if abs(ly - y) > 0.5 else None)
    ax.axhline(50, color="#c9c9c9", lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(3, 50.8, "even with the heuristic bot", fontsize=8, color=TEXT2)
    ax.set_xlabel("agent decisions trained on (millions)")
    ax.set_ylabel("win rate vs heuristic bot (%)")
    ax.set_ylim(30, 82)
    xmax = max(p[0] for c in curves.values() for p in c["points"]) / 1e6
    ax.set_xlim(0, xmax * 1.32)                                   # room for the end labels
    ax.legend(frameon=False, fontsize=8.5, loc="lower right", labelcolor=TEXT)
    fig.text(0.012, 0.965, "Win rate against the heuristic bot during training", fontsize=11, color=TEXT)
    fig.text(0.012, 0.925, "16,384 evaluation games per point, batched GPU engine", fontsize=8.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(IMG / "training_curves.png", facecolor="white")
    print("wrote", IMG / "training_curves.png")


def results_bars():
    res = json.loads((DATA / "results.json").read_text())["vs_milestone2"]
    names = [r["name"] for r in res]
    vals = [100 * r["win_rate"] for r in res]
    lo = [100 * (r["win_rate"] - r["ci95"][0]) for r in res]
    hi = [100 * (r["ci95"][1] - r["win_rate"]) for r in res]
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(res) + 1.4), dpi=150)
    style(ax)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.grid(axis="y", visible=False)
    y = list(range(len(res)))[::-1]
    colors = [ACCENT if r.get("highlight") else "#a6a6a6" for r in res]
    ax.barh(y, vals, height=0.62, color=colors, edgecolor="white", linewidth=2, zorder=2)
    ax.errorbar(vals, y, xerr=[lo, hi], fmt="none", ecolor=TEXT2, elinewidth=1, capsize=3, zorder=3)
    for yi, v, h in zip(y, vals, hi):
        ax.text(v + h + 1, yi, f"{v:.1f}%", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(y, names, fontsize=9, color=TEXT)
    ax.axvline(50, color="#c9c9c9", lw=1, ls=(0, (4, 3)), zorder=1)
    ax.set_xlim(0, 100)
    ax.set_xlabel("win rate (%), 2,000 games each, seats alternated, bars show the 95% interval")
    fig.text(0.012, 0.96, "Win rate against Milestone 2, the course's reference bot", fontsize=11, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(IMG / "results_vs_m2.png", facecolor="white")
    print("wrote", IMG / "results_vs_m2.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", nargs="*")
    args = ap.parse_args()
    if args.export:
        export(args.export)
    else:
        IMG.mkdir(parents=True, exist_ok=True)
        training_curves()
        results_bars()
