"""Plot a training run's metrics.jsonl.

    python scripts/plot_metrics.py runs/quick            # writes runs/quick/metrics.png
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir")
    args = p.parse_args()
    run = Path(args.run_dir)
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines() if line.strip()]
    steps = [r["step"] / 1e6 for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(steps, [100 * (r["train_win_rate"] or 0) for r in rows], lw=1, label="training games")
    for key in sorted({k for r in rows for k in r if k.startswith("eval/")}):
        pts = [(r["step"] / 1e6, 100 * r[key]) for r in rows if key in r]
        axes[0].plot(*zip(*pts), marker="o", label=key.replace("eval/", "eval vs "))
    axes[0].set(title="Win rate (%)", xlabel="steps (M)")
    axes[0].legend()
    axes[1].plot(steps, [r["mean_reward"] for r in rows], lw=1)
    axes[1].set(title="Mean shaped reward per step", xlabel="steps (M)")
    axes[2].plot(steps, [r["entropy"] for r in rows], lw=1, label="policy entropy")
    axes[2].plot(steps, [r["entropy_coef"] for r in rows], lw=1, label="entropy coef")
    axes[2].set(title="Entropy", xlabel="steps (M)")
    axes[2].legend()
    fig.tight_layout()
    out = run / "metrics.png"
    fig.savefig(out, dpi=120)
    print(out)


if __name__ == "__main__":
    main()
