"""Regenerate tests/data/golden.npz from the ORIGINAL notebook-era modules.

Run once from a directory containing the original ludo.py, state_utils.py
(82-dim) and state_utils_worked.py (37-dim):

    python tests/make_golden.py /path/to/original/Project_With_Renderer
"""

import random
import sys
from pathlib import Path

import numpy as np

src = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(src))

import ludo  # noqa: E402
import state_utils as su_v2  # noqa: E402
import state_utils_worked as su_v1  # noqa: E402

random.seed(1234)
records = {"pos": [], "roll": [], "turn": [], "v1": [], "v2": [], "rew_in": [], "rew": []}
env = ludo.Ludo()
while len(records["pos"]) < 400:
    state = env.reset()
    prev = None
    while not state[3] and len(records["pos"]) < 400:
        g0, g1, roll, _, turn = state
        p0 = [g.position for g in g0.gotis]
        p1 = [g.position for g in g1.gotis]
        if random.random() < 0.3:
            records["pos"].append(p0 + p1)
            records["roll"].append((list(roll) + [0, 0, 0])[:3])
            records["turn"].append(int(turn))
            records["v1"].append(su_v1.get_state_vector(state).numpy())
            records["v2"].append(su_v2.get_state_vector(state).numpy())
            if prev is not None:
                args = (prev[0], prev[1], p0, p1)
                records["rew_in"].append(sum(args, []))
                records["rew"].append(su_v2.calculate_reward_fast(*args))
        prev = (p0, p1)
        space = env.get_action_space()
        state = env.step(random.choice(space) if space else None)

out = Path(__file__).parent / "data" / "golden.npz"
out.parent.mkdir(exist_ok=True)
np.savez_compressed(out, **{k: np.array(v) for k, v in records.items()})
print("wrote", out, {k: np.array(v).shape for k, v in records.items()})
