"""How the 2-player networks do in 3- and 4-player games, without retraining (GPU).

    python scripts/multi_tournament.py -n 32768 --json docs/data/multiplayer.json [--out table.md]

For each player count, each agent plays against heuristic bots in the other seats, rotating
through every seat. A fair share is 1/players. See ludo_rl/multi.py for the rules and for the
two ways a 2-player network sees several opponents ("merged" and "experts"), and
docs/multiplayer.md for the results.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ludo_rl.multi import MultiAgent, play  # noqa: E402
from scripts.gpu_tournament import load  # noqa: E402

MODELS = {"ppo_final": "models/ppo_final.pt", "ppo_512x3": "models/ppo_512x3.pt",
          "ppo_pilot": "models/ppo_gpu_pilot.pt", "td_value": "models/td_value_pilot.pt",
          "ppo_multi": "models/ppo_multi.pt"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", "--games", type=int, default=32768)
    ap.add_argument("--players", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--out")
    ap.add_argument("--json")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    nets = {k: load(p, dev) for k, p in MODELS.items() if Path(p).exists()}

    def agent(spec):
        if spec in ("heuristic", "random"):
            return spec
        name, mode = spec.split(":")
        return MultiAgent(nets[name], mode)

    rows = []
    for n in args.players:
        modes = ["merged"] if n == 2 else ["merged", "experts"]
        specs = ["ppo_multi:learned"] if "ppo_multi" in nets else []
        specs += [f"{m}:{mode}" for m in ("ppo_final", "ppo_512x3", "ppo_pilot") for mode in modes]
        specs += [f"td_value:{mode}" for mode in (["merged"] if n == 2 else ["merged", "experts", "experts_mean"])]
        specs += ["heuristic"]
        for opp in ("heuristic", "random"):
            for spec in specs:
                if spec == opp:
                    continue
                t0 = time.time()
                rates, caps = play([agent(spec)] + [opp] * (n - 1), n, args.games, dev)
                rows.append({"players": n, "agent": spec, "opponents": opp, "win": rates[0],
                             "fair": 1 / n, "captures_per_game": caps, "games": args.games})
                print(f"{n}p {spec:>22} vs {opp:<9} {100 * rates[0]:5.1f}%  (fair {100 / n:.0f}%, "
                      f"{caps:.1f} captures/game, {time.time() - t0:.0f}s)", flush=True)
        if "ppo_multi" in nets:   # the fine-tuned model against the best 2-player agent at one table
            seats = ["ppo_multi:learned", "ppo_final:experts" if n > 2 else "ppo_final:merged", "heuristic", "random"][:n]
            rates, _ = play([agent(s) for s in seats], n, args.games, dev)
            rows.append({"players": n, "agent": "mixed table", "seats": seats, "win": rates, "games": args.games})
            print(f"{n}p mixed table " + ", ".join(f"{s} {100 * r:.1f}%" for s, r in zip(seats, rates)), flush=True)
        if n > 2:   # the two views head to head, with the heuristic and random filling the seats
            seats = ["ppo_final:experts", "ppo_final:merged", "heuristic", "random"][:n]
            rates, _ = play([agent(s) for s in seats], n, args.games, dev)
            rows.append({"players": n, "agent": "mixed table", "seats": seats, "win": rates, "games": args.games})
            print(f"{n}p mixed table " + ", ".join(f"{s} {100 * r:.1f}%" for s, r in zip(seats, rates)), flush=True)

    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=1))
    if args.out:
        lines = [f"Win rate against heuristic bots in every other seat ({args.games} games per row, seats rotated, greedy).", ""]
        for n in args.players:
            lines += [f"**{n} players** (fair share {100 / n:.0f}%)", "", "| agent | vs heuristic | vs random |", "|---|---|---|"]
            for spec in dict.fromkeys(r["agent"] for r in rows if r["players"] == n and r["agent"] != "mixed table"):
                cell = lambda o: next((f"{100 * r['win']:.1f}" for r in rows if r["players"] == n and r["agent"] == spec and r["opponents"] == o), "—")  # noqa: E731
                lines.append(f"| {spec} | {cell('heuristic')} | {cell('random')} |")
            lines.append("")
        Path(args.out).write_text("\n".join(lines))


if __name__ == "__main__":
    main()
