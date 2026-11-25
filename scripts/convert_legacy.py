"""Wrap a bare notebook ``.pth`` state dict in the ``ludo_rl/1`` checkpoint format.

The 82-dim notebook models were trained with a running observation normaliser
whose statistics were never saved. ``--calibrate`` rebuilds them: the model
plays ``--games`` games against ``--opponent`` while normalising online (exactly
how the notebook evaluated these models), every observation it acts on is
collected, and their mean / variance are frozen into the checkpoint.

    python scripts/convert_legacy.py --src old/optimized_latest_82.pth \
        --features v2 --arch mlp_ln --calibrate --opponent heuristic --out models/ppo82_league.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ludo_rl import checkpoint  # noqa: E402
from ludo_rl.arena import play_game  # noqa: E402
from ludo_rl.features import get_encoder  # noqa: E402
from ludo_rl.models import ActorCritic  # noqa: E402
from ludo_rl.normalization import RunningMeanStd  # noqa: E402
from ludo_rl.policies import PPOPolicy, make_policy, seed_everything  # noqa: E402


class _Recorder(PPOPolicy):
    """PPOPolicy with online normalisation that also keeps every raw observation."""

    def obs(self, state):
        raw = self.encode(state)
        self.seen.append(raw)
        x = torch.from_numpy(raw).unsqueeze(0)
        return self.obs_norm.normalize(x, update=True)


def calibrate(model, features, opponent_spec, games) -> RunningMeanStd:
    encode, dim = get_encoder(features)
    rec = _Recorder.from_model(model, features, None)
    rec.obs_norm = RunningMeanStd(dim)
    rec.seen = []
    opp = make_policy(opponent_spec)
    for g in range(games):
        play_game(rec, opp) if g % 2 == 0 else play_game(opp, rec)
    data = torch.from_numpy(np.stack(rec.seen))
    norm = RunningMeanStd(dim)
    norm.mean, norm.var, norm.count = data.mean(0), data.var(0, unbiased=False), float(len(data))
    print(f"calibrated on {len(data):,} observations from {games} games vs {opponent_spec}")
    return norm


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--features", required=True, choices=["v1", "v2"])
    p.add_argument("--arch", required=True, choices=["mlp", "mlp_ln"])
    p.add_argument("--calibrate", action="store_true", help="estimate and store observation statistics")
    p.add_argument("--opponent", default="heuristic")
    p.add_argument("--games", type=int, default=500)
    p.add_argument("--meta", default="{}", help="JSON merged into the checkpoint's meta")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    seed_everything(args.seed)

    _, dim = get_encoder(args.features)
    model = ActorCritic(dim, arch=args.arch)
    model.load_state_dict(torch.load(args.src, map_location="cpu", weights_only=True))
    model.eval()

    norm = calibrate(model, args.features, args.opponent, args.games) if args.calibrate else None
    meta = {"source": Path(args.src).name, **json.loads(args.meta)}
    if norm is not None:
        meta["obs_norm"] = f"calibrated: {args.games} games vs {args.opponent}, seed {args.seed}"
    checkpoint.save(args.out, model, args.features, norm, meta)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
