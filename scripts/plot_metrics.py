"""Plot one or more training runs (works for ludo_rl.train and ludo_rl.train_gpu).

    python scripts/plot_metrics.py runs/ppo_gpu                 # -> runs/ppo_gpu/metrics.png
    python scripts/plot_metrics.py runs/a runs/b --out cmp.png  # overlay several runs
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load(run: Path):
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines() if line.strip()]
    xkey = "learner_steps" if "learner_steps" in rows[0] else "step"
    return rows, xkey


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--out")
    args = p.parse_args()

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for run in map(Path, args.runs):
        rows, xkey = load(run)
        x = lambda r: r[xkey] / 1e6  # noqa: E731
        for key in sorted({k for r in rows for k in r if k.startswith("eval/")}):
            pts = [(x(r), 100 * r[key]) for r in rows if key in r]
            axes[0].plot(*zip(*pts), marker="o", ms=3, label=f"{run.name}: {key[5:]}")
        axes[1].plot([x(r) for r in rows], [100 * (r.get("train_win_rate") or 0) for r in rows], lw=1, label=run.name)
        ent = "entropy"
        axes[2].plot([x(r) for r in rows], [r[ent] for r in rows], lw=1, label=run.name)
    axes[0].set(title="Evaluation win rate (%)", xlabel=f"{xkey} (M)")
    axes[1].set(title="Win rate in training games (%)", xlabel=f"{xkey} (M)")
    axes[2].set(title="Policy entropy", xlabel=f"{xkey} (M)")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    out = Path(args.out) if args.out else Path(args.runs[0]) / "metrics.png"
    fig.savefig(out, dpi=120)
    print(out)


if __name__ == "__main__":
    main()
