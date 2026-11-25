"""Play one game between two policies and save it as a video.

    python -m ludo_rl.play models/ppo82_finetuned_m2.pt heuristic --out media/game.mp4
"""

from __future__ import annotations

import argparse

from ludo_rl.policies import make_policy, seed_everything
from ludo_rl.render import record_game, render_states, save_video


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("red", help="policy for player 0 (red)")
    p.add_argument("yellow", help="policy for player 1 (yellow)")
    p.add_argument("--out", default="game.mp4", help=".mp4 or .gif")
    p.add_argument("--fps", type=float, default=2)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--greedy", action="store_true")
    args = p.parse_args(argv)
    seed_everything(args.seed)

    states = record_game(make_policy(args.red, args.greedy), make_policy(args.yellow, args.greedy))
    winner = ("red", "yellow")[int(states[-1][4])]
    path = save_video(render_states(states), args.out, fps=args.fps)
    print(f"{len(states)} states, winner: {winner} -> {path}")


if __name__ == "__main__":
    main()
