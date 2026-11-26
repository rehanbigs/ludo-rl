"""Expectimax search on top of a trained afterstate actor-critic.

For every legal move, the exact resulting position is computed, then the next
roll is enumerated with its exact probabilities (a single die 1-5, 6+x, 6+6+x,
or three 6s which forfeit) and the critic's estimate is averaged over them:

* my move earned a bonus roll           -> my expected value over my next roll
* I still have dice and a legal move    -> my value with the remaining dice
* otherwise my turn is over             -> minus the opponent's expected value
                                           over their roll

When the roller has no legal move the turn passes again (one more level).
The critic was trained with potential-based shaping, so its estimate of the
outcome is ``V(s) + shaping * potential(s)``.

    policy = ExpectimaxPolicy.load("models/ppo_gpu.pt")
"""

from __future__ import annotations

from pathlib import Path

import torch

from ludo_rl.afterstate import AfterstateActorCritic, apply_moves, potential
from ludo_rl.gpu_env import legal_mask


def _roll_outcomes():
    """All distinct additions a fresh roll makes to the pending dice, with probabilities."""
    outs = []
    for v in range(1, 6):
        d = [0] * 6
        d[v - 1] = 1
        outs.append((d, 1 / 6))
    for v in range(1, 6):
        d = [0] * 6
        d[5], d[v - 1] = 1, 1
        outs.append((d, 1 / 36))
    for v in range(1, 6):
        d = [0] * 6
        d[5], d[v - 1] = 2, 1
        outs.append((d, 1 / 216))
    outs.append(([0] * 6, 1 / 216))  # three sixes: nothing
    add = torch.tensor([o[0] for o in outs])
    prob = torch.tensor([o[1] for o in outs])
    assert abs(float(prob.sum()) - 1) < 1e-9
    return add, prob


ROLL_ADD, ROLL_PROB = _roll_outcomes()   # [16, 6], [16]


class ExpectimaxPolicy:
    def __init__(self, model: AfterstateActorCritic, shaping: float = 0.5, name: str = "expectimax"):
        self.model = model.cpu().eval()
        self.shaping = shaping
        self.name = name

    @classmethod
    def load(cls, path, shaping: float | None = None):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model = AfterstateActorCritic(**ckpt["model_args"])
        model.load_state_dict(ckpt["state_dict"])
        if shaping is None:
            shaping = ckpt.get("meta", {}).get("shaping", 0.5)
        return cls(model, shaping, Path(path).stem + " +search")

    # ----------------------------------------------------------- values
    def _w(self, me, opp, dice):
        """Estimated outcome in [-1, 1] for the player ``me`` to move with ``dice``."""
        v = self.model.value(me, opp, dice) + self.shaping * potential(me, opp)
        v = v.clamp(-1, 1)
        return torch.where((me == 56).all(1), torch.ones_like(v), torch.where((opp == 56).all(1), -torch.ones_like(v), v))

    def _roll_value(self, me, opp, base, passes: int):
        """Expected value for ``me`` about to roll (dice ``base`` already pending)."""
        K, R = me.shape[0], ROLL_ADD.shape[0]
        rep = lambda x: x.repeat_interleave(R, 0)  # noqa: E731
        m, o = rep(me), rep(opp)
        d = rep(base) + ROLL_ADD.repeat(K, 1)
        val = self._w(m, o, d)
        stuck = ~legal_mask(m, d).any(1)
        if passes > 0 and bool(stuck.any()):
            i = stuck.nonzero().squeeze(1)
            val[i] = -self._roll_value(o[i], m[i], torch.zeros_like(d[i]), passes - 1)
        return (val.view(K, R) * ROLL_PROB.to(val.dtype)).sum(1)

    @torch.no_grad()
    def move_values(self, me, opp, dice, moves):
        """Value (for the mover) of each candidate move index in ``moves``."""
        K = len(moves)
        a = torch.tensor(moves)
        me2, opp2, dice2, bonus = apply_moves(me.expand(K, 4), opp.expand(K, 4), dice.expand(K, 6), a)
        out = torch.zeros(K)
        won = (me2 == 56).all(1)
        keep_going = ~bonus & ~won & legal_mask(me2, dice2).any(1)
        turn_over = ~bonus & ~won & ~keep_going
        if bool(bonus.any()):
            i = bonus.nonzero().squeeze(1)
            out[i] = self._roll_value(me2[i], opp2[i], dice2[i], passes=1)
        if bool(keep_going.any()):
            i = keep_going.nonzero().squeeze(1)
            out[i] = self._w(me2[i], opp2[i], dice2[i])
        if bool(turn_over.any()):
            i = turn_over.nonzero().squeeze(1)
            out[i] = -self._roll_value(opp2[i], me2[i], torch.zeros_like(dice2[i]), passes=1)
        out[won] = 1.0
        return out

    # ------------------------------------------------------- interface
    def get_action(self, state, action_space):
        if not action_space:
            return None
        g0, g1, roll, _, turn = state
        mine, theirs = (g0, g1) if int(turn) == 0 else (g1, g0)
        me = torch.tensor([[g.position for g in mine.gotis]])
        opp = torch.tensor([[g.position for g in theirs.gotis]])
        dice = torch.zeros(1, 6, dtype=torch.long)
        for r in roll:
            dice[0, r - 1] += 1
        moves = sorted({(roll[di] - 1) * 4 + p for di, p in action_space})
        if len(moves) == 1:
            best = moves[0]
        else:
            best = moves[int(self.move_values(me, opp, dice, moves).argmax())]
        v, p = best // 4 + 1, best % 4
        for di, pp in action_space:
            if pp == p and roll[di] == v:
                return (di, pp)
        return action_space[0]


# ---------------------------------------------------------------------------
# Players for afterstate *value* models (ludo_rl.train_td.AfterstateValue)
# ---------------------------------------------------------------------------
def _state_tensors(state):
    g0, g1, roll, _, turn = state
    mine, theirs = (g0, g1) if int(turn) == 0 else (g1, g0)
    me = torch.tensor([[g.position for g in mine.gotis]])
    opp = torch.tensor([[g.position for g in theirs.gotis]])
    dice = torch.zeros(1, 6, dtype=torch.long)
    for r in roll:
        dice[0, r - 1] += 1
    return me, opp, dice, roll


def _to_engine_action(best, roll, action_space):
    v, p = best // 4 + 1, best % 4
    for di, pp in action_space:
        if pp == p and roll[di] == v:
            return (di, pp)
    return action_space[0]


class ValuePolicy:
    """Greedy in V(afterstate); with ``search=True`` looks one roll further:
    each move is scored by the expectation, over the next roll, of the next
    player's best reply value (sign-flipped for the opponent)."""

    def __init__(self, model, search: bool = False, name: str = "value"):
        self.model = model.cpu().eval()
        self.search = search
        self.name = name + (" +search" if search else "")

    @classmethod
    def load(cls, path, search: bool = False):
        from ludo_rl.train_td import load_value_model

        return cls(load_value_model(path), search, Path(path).stem)

    def _best_reply(self, me, opp, dice):
        """max over legal moves of V for the mover; also returns which rows had a legal move."""
        mask = legal_mask(me, dice)
        has = mask.any(1)
        vals = self.model.move_values(me, opp, dice, mask | ~has.unsqueeze(1))
        return vals.max(1).values, has

    @torch.no_grad()
    def move_values(self, me, opp, dice, moves):
        K, R = len(moves), ROLL_ADD.shape[0]
        a = torch.tensor(moves)
        me2, opp2, d2, bonus = apply_moves(me.expand(K, 4), opp.expand(K, 4), dice.expand(K, 6), a)
        own = self.model(me2, opp2, d2, bonus)                     # 1-ply value (fallback)
        out = own.clone()
        if not self.search:
            return torch.where((me2 == 56).all(1), torch.ones_like(out), out)
        rep = lambda x: x.repeat_interleave(R, 0)  # noqa: E731
        prob = ROLL_PROB.to(own.dtype)
        again = legal_mask(me2, d2).any(1)
        # (1) bonus roll: I roll again on top of any remaining dice
        i = bonus.nonzero().squeeze(1)
        if i.numel():
            d = rep(d2[i]) + ROLL_ADD.repeat(i.numel(), 1)
            best, has = self._best_reply(rep(me2[i]), rep(opp2[i]), d)
            best = torch.where(has, best, rep(own[i]))
            out[i] = (best.view(-1, R) * prob).sum(1)
        # (2) dice left and a legal move: I move again, no chance node
        j = (~bonus & again).nonzero().squeeze(1)
        if j.numel():
            best, _ = self._best_reply(me2[j], opp2[j], d2[j])
            out[j] = best
        # (3) turn over: the opponent rolls fresh dice
        k = (~bonus & ~again).nonzero().squeeze(1)
        if k.numel():
            d = ROLL_ADD.repeat(k.numel(), 1)
            best, has = self._best_reply(rep(opp2[k]), rep(me2[k]), d)
            best = torch.where(has, -best, rep(own[k]))
            out[k] = (best.view(-1, R) * prob).sum(1)
        return torch.where((me2 == 56).all(1), torch.ones_like(out), out)

    def get_action(self, state, action_space):
        if not action_space:
            return None
        me, opp, dice, roll = _state_tensors(state)
        moves = sorted({(roll[di] - 1) * 4 + p for di, p in action_space})
        best = moves[0] if len(moves) == 1 else moves[int(self.move_values(me, opp, dice, moves).argmax())]
        return _to_engine_action(best, roll, action_space)
