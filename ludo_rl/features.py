"""Observation encoders and reward shaping.

Two encoders exist, matching the two model families that are still loadable:

* ``v1`` (37 dims) - per-piece geometry + "action hints"; used by the
  ``ppo37_*`` models (Nov 2025, plain MLP actor-critic, no normalisation).
* ``v2`` (82 dims) - adds opponent pieces, a 4x4 relative-distance matrix,
  per-piece risk features and a global race summary; used by the ``ppo82_*``
  models (Dec 2025, LayerNorm actor-critic + running observation normalisation).

Both are written from the point of view of the player whose turn it is, so one
network can play either seat. Do not change the arithmetic: the trained weights
depend on the exact values (they were produced by ``torch.FloatTensor(list)``,
i.e. float64 maths rounded to float32, which is what we do here too).

Encoders for the intermediate 17/29/30/54/68-dim experiments were overwritten
during the project and are not recoverable; see docs/EXPERIMENTS.md.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from ludo_rl.game import DESTINATION, HOME_COLUMN_START, SAFE_SQUARES

_SAFE = frozenset(SAFE_SQUARES)


def _split(state):
    gotis_0, gotis_1, roll, _terminated, player_turn = state
    if player_turn == 0:
        mine, theirs = gotis_0.gotis, gotis_1.gotis
    else:
        mine, theirs = gotis_1.gotis, gotis_0.gotis
    dice = roll[0] if roll else 0
    return [g.position for g in mine], [g.position for g in theirs], dice


def _to_my_frame(pos: int) -> int:
    return pos + 26 if pos <= 24 else pos - 26


# --------------------------------------------------------------------- v1 (37)
def encode_v1(state) -> np.ndarray:
    my_locs, opp_raw, dice = _split(state)
    opp_locs = [_to_my_frame(p) for p in opp_raw if p != -1 and p <= 50]

    out: list[float] = []
    for pos in my_locs:
        out.append((pos + 1) / 57.0)
        out.append(1.0 if pos in _SAFE else 0.0)
        out.append(1.0 if pos == -1 else 0.0)

        dist_behind = 1.0
        dist_ahead = 1.0
        if pos != -1 and pos <= 50:
            for op in opp_locs:
                diff = pos - op
                if 0 < diff <= 10:
                    dist_behind = min(dist_behind, diff / 10.0)
                diff_ahead = op - pos
                if 0 < diff_ahead <= 10:
                    dist_ahead = min(dist_ahead, diff_ahead / 10.0)
        out.append(dist_behind)
        out.append(dist_ahead)

        can_kill = becomes_safe = can_win = can_unlock = 0.0
        if pos == -1 and dice == 6:
            can_unlock = 1.0
        if pos != -1 and dice > 0:
            target = pos + dice
            if target <= DESTINATION:
                if target in opp_locs and target not in _SAFE:
                    can_kill = 1.0
                if target in _SAFE and pos not in _SAFE:
                    becomes_safe = 1.0
                if target == DESTINATION:
                    can_win = 1.0
        out.extend([can_kill, becomes_safe, can_win, can_unlock])

    out.append(dice / 6.0)
    return np.asarray(out, dtype=np.float32)


# --------------------------------------------------------------------- v2 (82)
def encode_v2(state) -> np.ndarray:
    my_locs, opp_raw, dice = _split(state)
    # Opponent pieces on the outer track, mapped to my numbering; -1 otherwise.
    opp_locs = [_to_my_frame(p) if (p != -1 and p <= 50) else -1 for p in opp_raw]

    out: list[float] = []

    # A. my pieces (4 x 5)
    for pos in my_locs:
        out.append((pos + 2) / 60.0)
        out.append(1.0 if pos in _SAFE else 0.0)
        out.append(1.0 if pos == -1 else 0.0)
        out.append(1.0 if pos >= HOME_COLUMN_START else 0.0)
        out.append(1.0 if pos != -1 and my_locs.count(pos) > 1 else 0.0)

    # B. opponent pieces (4 x 4)
    for mapped, raw in zip(opp_locs, opp_raw):
        out.append((mapped + 2) / 60.0)
        out.append(1.0 if raw in _SAFE else 0.0)
        out.append(1.0 if raw == -1 else 0.0)
        out.append(1.0 if 0 <= mapped <= 50 else 0.0)

    # C. relative distance matrix (4 x 4); 1.0 = far / not on track
    for my_p in my_locs:
        for opp_p in opp_locs:
            dist = 1.0
            if my_p != -1 and my_p <= 50 and opp_p != -1 and opp_p <= 50:
                d = my_p - opp_p
                if -15 <= d <= 15:
                    dist = (d + 15) / 30.0
            out.append(dist)

    # D. consequences of moving each piece with the current die (4 x 6)
    for pos in my_locs:
        kill = safe = win = unlock = die_risk = become_risk = 0.0
        if dice > 0:
            if pos == -1:
                if dice == 6:
                    unlock = 1.0
                    safe = 1.0
            else:
                tgt = pos + dice
                if tgt <= DESTINATION:
                    if tgt == DESTINATION:
                        win = 1.0
                    if tgt in _SAFE:
                        safe = 1.0
                    if tgt in opp_locs and tgt not in _SAFE:
                        kill = 1.0
                    if tgt <= 50 and tgt not in _SAFE:
                        for op in opp_locs:
                            if op != -1 and op <= 50 and 1 <= tgt - op <= 6:
                                die_risk = 1.0
                                break
                    if pos in _SAFE and tgt not in _SAFE:
                        become_risk = 1.0
        out.extend([kill, safe, win, unlock, die_risk, become_risk])

    # E. race summary + die (6)
    my_prog = sum(p if p != -1 else 0 for p in my_locs)
    opp_prog = sum(p if p != -1 else 0 for p in opp_locs)
    out.append(my_prog / 250.0)
    out.append(opp_prog / 250.0)
    out.append((my_prog - opp_prog) / 100.0)
    out.append(dice / 6.0)
    out.append(1.0 if dice == 6 else 0.0)
    out.append(1.0 if dice == 1 else 0.0)

    return np.asarray(out, dtype=np.float32)


ENCODERS: dict[str, tuple[Callable, int]] = {
    "v1": (encode_v1, 37),
    "v2": (encode_v2, 82),
}


def get_encoder(name: str) -> tuple[Callable, int]:
    try:
        return ENCODERS[name]
    except KeyError:
        raise ValueError(f"unknown feature set {name!r}; choose from {sorted(ENCODERS)}") from None


# ---------------------------------------------------------------------- reward
def shaped_reward(prev_my, prev_opp, cur_my, cur_opp) -> float:
    """Reward used to train the ``ppo82`` models (positions in each owner's frame).

    +20 win (terminal), +1.5 per capture, -1.2 per piece lost, +3 per piece home,
    +0.3 unlock, +0.8 entering the home column, +0.1 reaching a safe square,
    +0.002 per square advanced, -0.001 per step.
    """
    if all(p == DESTINATION for p in cur_my):
        return 20.0

    reward = -0.001
    killed = sum(1 for i in range(4) if prev_opp[i] > -1 and cur_opp[i] == -1)
    reward += 1.5 * killed
    died = sum(1 for i in range(4) if prev_my[i] > -1 and cur_my[i] == -1)
    reward -= 1.2 * died

    for p, c in zip(prev_my, cur_my):
        if p == c:
            continue
        if c == DESTINATION:
            reward += 3.0
        if p == -1 and c == 0:
            reward += 0.3
        if c >= HOME_COLUMN_START and p < HOME_COLUMN_START:
            reward += 0.8
        if c in _SAFE and p not in _SAFE:
            reward += 0.1
        if c > p and p != -1 and c < 51:
            reward += (c - p) * 0.002
    return reward


WIN_REWARD = 20.0
