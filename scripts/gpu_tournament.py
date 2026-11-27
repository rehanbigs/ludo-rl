"""Round-robin between GPU-trained checkpoints (afterstate PPO or TD value models) on the GPU engine.

    python scripts/gpu_tournament.py runs/long_h256/step_*.pt models/ppo_gpu_pilot.pt -n 16384 --out docs/tournament.md
    python scripts/gpu_tournament.py --vs models/ppo_gpu_pilot.pt runs/long_h256/step_0*.pt   # each vs one reference

Every pair plays ``-n`` games (seats alternate), greedy play. Also reports each
model vs the GPU heuristic. 16k games per pair gives a ~±0.8% 95% interval.
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ludo_rl.afterstate import AfterstateActorCritic  # noqa: E402
from ludo_rl.train_gpu import evaluate_gpu  # noqa: E402
from ludo_rl.train_td import AfterstateValue  # noqa: E402


def load(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    from ludo_rl.full4 import FullActorCritic
    from ludo_rl.multi import SeatedActorCritic

    cls = {"afterstate": AfterstateActorCritic, "afterstate_value": AfterstateValue, "seated": SeatedActorCritic,
           "full4": FullActorCritic}[ck["kind"]]
    m = cls(**ck["model_args"]).to(device)
    m.load_state_dict(ck["state_dict"])
    return m.eval()


def label(p):
    p = Path(p)
    return p.stem if p.parent.name in ("models", "") else f"{p.parent.name}/{p.stem}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+")
    ap.add_argument("-n", "--games", type=int, default=16384)
    ap.add_argument("--vs", help="play every model against this one only (instead of round-robin)")
    ap.add_argument("--out")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    names = [label(p) for p in args.models]
    models = [load(p, dev) for p in args.models]

    lines = []
    if args.vs:
        ref = load(args.vs, dev)
        lines += [f"Win rate vs `{label(args.vs)}` and vs the GPU heuristic ({args.games} games each, greedy).", "",
                  f"| model | vs {label(args.vs)} | vs heuristic |", "|---|---|---|"]
        for n, m in zip(names, models):
            a = evaluate_gpu(m, "model", args.games, dev, opponent_model=ref)
            h = evaluate_gpu(m, "heuristic", args.games, dev)
            lines.append(f"| {n} | {100 * a:.1f} | {100 * h:.1f} |")
            print(lines[-1], flush=True)
    else:
        k = len(models)
        wr = [[None] * k for _ in range(k)]
        for i in range(k):
            for j in range(i + 1, k):
                wr[i][j] = evaluate_gpu(models[i], "model", args.games, dev, opponent_model=models[j])
                wr[j][i] = 1 - wr[i][j]
                print(f"{names[i]} vs {names[j]}: {100 * wr[i][j]:.1f}%", flush=True)
        heur = [evaluate_gpu(m, "heuristic", args.games, dev) for m in models]
        lines += [f"Win rate of row vs column ({args.games} games per pair, greedy, GPU engine).", "",
                  "| | " + " | ".join(names) + " | mean | vs heuristic |", "|---" * (k + 3) + "|"]
        order = sorted(range(k), key=lambda i: -sum(x for x in wr[i] if x is not None))
        for i in order:
            row = [wr[i][j] for j in range(k) if j != i]
            cells = ["—" if i == j else f"{100 * wr[i][j]:.1f}" for j in range(k)]
            lines.append(f"| **{names[i]}** | " + " | ".join(cells) +
                         f" | {100 * sum(row) / max(len(row), 1):.1f} | {100 * heur[i]:.1f} |")
    text = "\n".join(lines) + "\n"
    print("\n" + text)
    if args.out:
        Path(args.out).write_text(text)


if __name__ == "__main__":
    main()
