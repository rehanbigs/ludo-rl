"""Evaluate policies head-to-head.

    # one duel (A's win rate, both seat orders, 95% CI)
    python -m ludo_rl.evaluate models/ppo82_finetuned_m2.pt milestone2 -n 1000

    # round-robin table, written as markdown
    python -m ludo_rl.evaluate --league models/*.pt heuristic milestone2 random -n 500 --out docs/league.md

Policy specs: random | heuristic | milestone2 | path/to/checkpoint.pt
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

from ludo_rl.arena import duel, wilson_interval
from ludo_rl.policies import make_policy, seed_everything


def _label(spec: str) -> str:
    return Path(spec).stem if Path(spec).exists() else spec


def run_league(specs, n_games, greedy, norm, progress=True) -> tuple[str, dict]:
    labels = [_label(s) for s in specs]
    table = {(a, b): None for a in labels for b in labels if a != b}
    for (sa, la), (sb, lb) in itertools.combinations(zip(specs, labels), 2):
        res = duel(make_policy(sa, greedy, norm=norm), make_policy(sb, greedy, norm=norm), n_games, progress)
        table[(la, lb)] = res.win_rate
        table[(lb, la)] = 1 - res.win_rate
        print(res.summary(), flush=True)

    lines = [f"Win rate of row vs column ({n_games} games per pair, seats alternated).", "",
             "| | " + " | ".join(labels) + " | mean |", "|---" * (len(labels) + 2) + "|"]
    for a in labels:
        row = [table[(a, b)] for b in labels if b != a]
        cells = ["—" if a == b else f"{100 * table[(a, b)]:.1f}" for b in labels]
        lines.append(f"| **{a}** | " + " | ".join(cells) + f" | {100 * sum(row) / len(row):.1f} |")
    return "\n".join(lines) + "\n", {f"{a}|{b}": v for (a, b), v in table.items()}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("policies", nargs="+", help="two specs for a duel, or many with --league")
    p.add_argument("-n", "--games", type=int, default=1000)
    p.add_argument("--league", action="store_true", help="round-robin between all given policies")
    p.add_argument("--greedy", action="store_true", help="PPO policies take the argmax move instead of sampling")
    p.add_argument("--norm", default="auto", choices=["auto", "online", "none"],
                   help="observation normalisation for PPO checkpoints (default: stored statistics)")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--out", help="write results (.md for league table, .json otherwise)")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)
    seed_everything(args.seed)

    if args.league:
        text, raw = run_league(args.policies, args.games, args.greedy, args.norm, not args.quiet)
        print("\n" + text)
        if args.out:
            Path(args.out).write_text(text if args.out.endswith(".md") else json.dumps(raw, indent=2))
        return

    if len(args.policies) != 2:
        p.error("a duel needs exactly two policies (use --league for more)")
    a, b = (make_policy(s, args.greedy, norm=args.norm) for s in args.policies)
    res = duel(a, b, args.games, progress=not args.quiet)
    print(res.summary())
    if args.out:
        lo, hi = wilson_interval(res.wins_a, res.games)
        Path(args.out).write_text(json.dumps({
            "a": args.policies[0], "b": args.policies[1], "games": res.games, "wins_a": res.wins_a,
            "win_rate": res.win_rate, "ci95": [lo, hi], "greedy": args.greedy, "norm": args.norm, "seed": args.seed,
        }, indent=2))


if __name__ == "__main__":
    main()
