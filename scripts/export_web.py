"""Export trained models, board geometry and parity fixtures for the web player (web/).

    python scripts/export_web.py            # writes web/models/*.js, web/data/board.js, web/tests/fixtures.json

Weights are stored as base64 little-endian float32 per tensor inside small classic
scripts, so web/index.html works straight from the file system (no server, no fetch).
"""

import base64
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ludo_rl import board_layout as layout  # noqa: E402
from ludo_rl.afterstate import AfterstateActorCritic, apply_moves, encode  # noqa: E402
from ludo_rl.game import SAFE_SQUARES, Ludo  # noqa: E402
from ludo_rl.gpu_env import legal_mask  # noqa: E402
from ludo_rl.train_td import AfterstateValue  # noqa: E402

WEB = ROOT / "web"

# id, checkpoint, display name, one-line description, win rate vs Milestone 2 (reference engine)
MODELS = [
    ("ppo_final", "models/ppo_final.pt", "PPO final", "Policy trained on 425M decisions", 0.795),
    ("td_search", "models/td_value_pilot.pt", "TD(λ) + lookahead", "Value network, looks one roll ahead", 0.789),
    ("ppo_512x3", "models/ppo_512x3.pt", "PPO 512×3", "Larger network, same recipe", 0.771),
    ("ppo_pilot", "models/ppo_gpu_pilot.pt", "PPO pilot", "36 minutes of training", 0.768),
]
# fine-tuned for 2-4 players (ludo_rl/train_multi.py); its Milestone 2 rate is filled in after evaluation
MULTI_MODEL = ("ppo_multi", "models/ppo_multi.pt", "PPO 2–4 players", "PPO final fine-tuned on 2-4 player games", None)


def load(path):
    ck = torch.load(ROOT / path, map_location="cpu", weights_only=False)
    from ludo_rl.multi import SeatedActorCritic

    cls = {"afterstate": AfterstateActorCritic, "afterstate_value": AfterstateValue, "seated": SeatedActorCritic}[ck["kind"]]
    m = cls(**ck["model_args"])
    m.load_state_dict(ck["state_dict"])
    return ck["kind"], m.eval()


def mlp_layers(seq: torch.nn.Sequential):
    """[{w, b, ln_w, ln_b}..., {w, b}] for Linear-LayerNorm-SiLU blocks and a final Linear."""
    mods = list(seq)
    out, i = [], 0
    while i < len(mods):
        lin = mods[i]
        layer = {"w": lin.weight.detach().numpy(), "b": lin.bias.detach().numpy()}
        if i + 1 < len(mods) and isinstance(mods[i + 1], torch.nn.LayerNorm):
            layer["ln_w"] = mods[i + 1].weight.detach().numpy()
            layer["ln_b"] = mods[i + 1].bias.detach().numpy()
            i += 3
        else:
            i += 1
        out.append(layer)
    return out


def pack(layers):
    packed = []
    for layer in layers:
        entry = {}
        for k, v in layer.items():
            arr = np.ascontiguousarray(v, dtype="<f4")
            entry[k] = {"shape": list(arr.shape), "data": base64.b64encode(arr.tobytes()).decode()}
        packed.append(entry)
    return packed


def _lin(m):
    return {"w": m.weight.detach().numpy(), "b": m.bias.detach().numpy()}


def _set_head(h):
    return {"trunk": pack(mlp_layers(h.trunk)), "out": pack([_lin(h.out)])[0], "attn": pack([_lin(h.attn)])[0],
            "mix": pack([_lin(h.mix[0]), _lin(h.mix[2])])}


def export_models(multi_rate=None):
    (WEB / "models").mkdir(parents=True, exist_ok=True)
    index = []
    nets = {}
    models = list(MODELS)
    if (ROOT / MULTI_MODEL[1]).exists():
        models.insert(0, MULTI_MODEL[:4] + (multi_rate,))
    for mid, path, name, desc, wr in models:
        kind, m = load(path)
        if kind == "seated":
            body = {"kind": "seated", "actor": _set_head(m.actor), "critic": _set_head(m.critic)}
        elif kind == "afterstate":
            body = {"kind": "policy", "actor": pack(mlp_layers(m.actor)), "critic": pack(mlp_layers(m.critic))}
        else:
            body = {"kind": "value", "value": pack(mlp_layers(m.net)), "search": mid == "td_search"}
        body.update({"id": mid, "name": name})
        js = f"(globalThis.LUDO_MODELS = globalThis.LUDO_MODELS || {{}})[{json.dumps(mid)}] = {json.dumps(body)};\n"
        (WEB / "models" / f"{mid}.js").write_text(js)
        size = (WEB / "models" / f"{mid}.js").stat().st_size
        index.append({"id": mid, "name": name, "description": desc, "vsMilestone2": wr, "kind": body["kind"],
                      "file": f"models/{mid}.js", "bytes": size})
        nets[mid] = (kind, m)
        print(f"{mid}: {size / 1e6:.2f} MB")
    index += [
        {"id": "heuristic", "name": "Heuristic bot", "description": "Hand-written rules: finish, capture, enter, run",
         "vsMilestone2": 0.511, "kind": "heuristic"},
        {"id": "random", "name": "Random", "description": "Any legal move, uniformly", "vsMilestone2": 0.149,
         "kind": "random"},
    ]
    return index, nets


def export_board():
    red = {int(k): list(v) for k, v in layout.position_to_coordinate_mapping_red.items()}
    yellow = {int(k): list(v) for k, v in layout.position_to_coordinate_mapping_yellow.items()}
    board = {
        "grid": 17,
        "paths": [[red[i] for i in range(57)], [yellow[i] for i in range(57)]],
        "yards": [[[3, 12], [4, 12], [3, 13], [4, 13]], [[12, 3], [13, 3], [12, 4], [13, 4]]],
        "safe": sorted({tuple(red[i]) for i in SAFE_SQUARES if i <= 50} | {tuple(yellow[25])}),
    }
    return board


def fixtures(nets, n_states=150, n_games=40):
    """Positions with expected network outputs, and full games for engine parity."""
    random.seed(7)
    torch.manual_seed(7)
    states = []
    env = Ludo()
    while len(states) < n_states:
        s = env.reset()
        while not s[3] and len(states) < n_states:
            space = env.get_action_space()
            if space and random.random() < 0.35:
                turn = int(s[4])
                me = [g.position for g in env.all_gotis[turn].gotis]
                opp = [g.position for g in env.all_gotis[1 - turn].gotis]
                dice = [s[2].count(v) for v in range(1, 7)]
                states.append({"me": me, "opp": opp, "dice": dice})
            s = env.step(random.choice(space) if space else None)

    me = torch.tensor([x["me"] for x in states])
    opp = torch.tensor([x["opp"] for x in states])
    dice = torch.tensor([x["dice"] for x in states])
    mask = legal_mask(me, dice)
    enc = encode(me, opp, dice, torch.zeros(len(states), dtype=torch.bool))
    out = {"states": states, "mask": mask.int().tolist(), "encode": enc.tolist(), "models": {}}
    from ludo_rl.search import ValuePolicy

    with torch.no_grad():
        for mid, (kind, m) in nets.items():
            if kind == "afterstate":
                out["models"][mid] = {"logits": m.logits(me, opp, dice, mask).clamp(min=-1e9).tolist(),
                                      "value": m.value(me, opp, dice).tolist()}
            else:
                vals = []
                vp = ValuePolicy(m, search=(mid == "td_search"))
                for k in range(len(states)):
                    moves = mask[k].nonzero().flatten().tolist()
                    row = [None] * 24
                    if moves:
                        mv = vp.move_values(me[k:k + 1], opp[k:k + 1], dice[k:k + 1], moves)
                        for a, v in zip(moves, mv.tolist()):
                            row[a] = v
                    vals.append(row)
                out["models"][mid] = {"move_values": vals}

    # afterstate parity for every legal move of the first 60 states
    after = []
    for k in range(60):
        for a in mask[k].nonzero().flatten().tolist():
            m2, o2, d2, b2 = apply_moves(me[k:k + 1], opp[k:k + 1], dice[k:k + 1], torch.tensor([a]))
            after.append({"k": k, "a": a, "me": m2[0].tolist(), "opp": o2[0].tolist(), "dice": d2[0].tolist(),
                          "bonus": bool(b2[0])})
    out["afterstates"] = after

    # full games: rolls in the order the engine draws them, actions as (dice_index, piece)
    games = []
    for _ in range(n_games):
        rolls = []
        from ludo_rl.game import Dice

        orig = Dice.roll

        def rec(self, _orig=orig):
            r = _orig(self)
            rolls.append(list(r))
            return r

        Dice.roll = rec
        try:
            env = Ludo()
            s = env._get_state()
            steps = []
            while not s[3]:
                space = env.get_action_space()
                a = random.choice(space) if space else None
                s = env.step(a)
                steps.append({"action": list(a) if a else None,
                              "pos": [[g.position for g in env.all_gotis[p].gotis] for p in (0, 1)],
                              "turn": int(s[4]), "roll": list(s[2]), "done": bool(s[3])})
        finally:
            Dice.roll = orig
        games.append({"rolls": rolls, "steps": steps})
    out["games"] = games
    return out


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--multi-rate", type=float, help="ppo_multi's measured win rate vs Milestone 2")
    index, nets = export_models(ap.parse_args().multi_rate)
    nets = {k: v for k, v in nets.items() if v[0] != "seated"}      # the 2-player fixtures cover the others
    (WEB / "data").mkdir(parents=True, exist_ok=True)
    data = {"models": index, "board": export_board()}
    (WEB / "data" / "data.js").write_text(f"globalThis.LUDO_DATA = {json.dumps(data)};\n")
    (WEB / "tests").mkdir(parents=True, exist_ok=True)
    (WEB / "tests" / "fixtures.json").write_text(json.dumps(fixtures(nets)))
    print("wrote web/data/data.js and web/tests/fixtures.json")


if __name__ == "__main__":
    main()
