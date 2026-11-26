"""Record 3- and 4-player games and move scores from ludo_rl/multi.py for the web player's parity test.

    python scripts/export_multi_fixtures.py      # writes web/tests/fixtures_multi.json
"""

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ludo_rl.multi import CELL25, VecLudoN, apply_moves_view, encode_view, pad_rivals  # noqa: E402
from scripts.gpu_tournament import load  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def games(players, k, seed):
    """Random-play games with the dice of every roll, replayable in the JS engine."""
    out = []
    for g in range(k):
        torch.manual_seed(seed + g)
        env = VecLudoN(1, players, "cpu", pieces_out=g % 3, record_rolls=True)
        steps = []
        while not bool(env.done[0]):
            mask = env.legal()
            a = torch.multinomial(mask.float() + 1e-9, 1).squeeze(1) if mask.any() else torch.zeros(1, dtype=torch.long)
            act = [int(a) // 4 + 1, int(a) % 4] if mask.any() else None
            env.tick(a, mask)
            steps.append({"action": act, "pos": env.pos[0].tolist(), "turn": int(env.turn[0]), "done": bool(env.done[0])})
        out.append({"players": players, "piecesOut": g % 3, "rolls": env.roll_log, "steps": steps})
    return out


@torch.no_grad()
def states(players, n, seed, ppo, td, seated=None):
    torch.manual_seed(seed)
    env = VecLudoN(256, players, "cpu", pieces_out=1)
    out = []
    for i in range(400):
        mask = env.legal()
        if i % 4 == 3:
            me, rivals, dice = env.view()
            for r in mask.any(1).nonzero(as_tuple=True)[0][:2].tolist():
                moves = mask[r].nonzero(as_tuple=True)[0]
                k = len(moves)
                flat = rivals[r].reshape(1, -1).expand(k, -1)
                me2, opp2, d2, bonus = apply_moves_view(me[r].expand(k, 4), flat, dice[r].expand(k, 6), moves)
                pol = sum(ppo.actor(encode_view(me2, opp2[:, 4 * j: 4 * j + 4], d2, bonus)).squeeze(-1) for j in range(players - 1))
                val = sum(torch.tanh(td.net(encode_view(me2, opp2[:, 4 * j: 4 * j + 4], d2, bonus)).squeeze(-1)) for j in range(players - 1)) / (players - 1)
                val = torch.where((me2 == 56).all(1), torch.ones_like(val), val)
                rec = {"players": players, "pos": env.pos[r].tolist(), "turn": int(env.turn[r]), "dice": dice[r].tolist(),
                       "opp": rivals[r].reshape(-1).tolist(), "moves": moves.tolist(),
                       "ppo": pol.tolist(), "td": val.tolist()}
                if seated is not None:
                    riv, present = pad_rivals(rivals[r:r + 1])
                    lg = seated.logits(me[r:r + 1], riv, present, dice[r:r + 1], mask[r:r + 1])[0, moves]
                    v, w = seated.value(me[r:r + 1], riv, present, dice[r:r + 1], attention=True)
                    rec["seated"] = lg.tolist()
                    rec["seated_value"] = float(v[0])
                    rec["seated_attention"] = w[0, :players - 1].tolist()
                out.append(rec)
        if len(out) >= n:
            break
        env.tick(torch.multinomial(mask.float() + 1e-9, 1).squeeze(1), mask)
    return out[:n]


def main():
    ppo = load(ROOT / "models/ppo_final.pt", "cpu")
    td = load(ROOT / "models/td_value_pilot.pt", "cpu")
    multi = ROOT / "models/ppo_multi.pt"
    seated = load(multi, "cpu") if multi.exists() else None
    data = {"games": games(3, 6, 100) + games(4, 6, 200),
            "states": states(2, 40, 3, ppo, td, seated) + states(3, 80, 1, ppo, td, seated) + states(4, 80, 2, ppo, td, seated),
            "cell25": CELL25}
    path = ROOT / "web/tests/fixtures_multi.json"
    path.write_text(json.dumps(data))
    print(f"wrote {path.relative_to(ROOT)}: {len(data['games'])} games, {len(data['states'])} positions, "
          f"{sum(1 for s in data['states'] for o in s['opp'] if o == CELL25)} pieces on cell 25")


if __name__ == "__main__":
    main()
