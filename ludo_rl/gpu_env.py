"""Batched Ludo engine in PyTorch: thousands of games stepped at once on the GPU.

Rules are identical to ``ludo_rl.game.Ludo`` (verified move-by-move in
tests/test_gpu_env.py). Differences in representation only:

* pending dice are a multiset ``dice[n, v-1]`` = number of pending dice showing v
  (the order of pending dice never matters for the rules);
* an action is ``(v - 1) * 4 + piece``: *which die value* and *which piece*,
  so the agent can choose the die (the original policies could not);
* a player with no legal move passes (``Ludo.step(None)``); ``tick`` does that
  as part of the same batched update, ``settle`` does it eagerly.

All per-step operations are masked tensor ops with no GPU->CPU synchronisation,
so a training tick costs a fixed handful of kernel launches regardless of N.
"""

from __future__ import annotations

import torch

from ludo_rl.game import SAFE_SQUARES


def first_true(m: torch.Tensor) -> torch.Tensor:
    seen = m[..., 0]
    out = [seen]
    for k in range(1, m.shape[-1]):
        out.append(m[..., k] & ~seen)
        seen = seen | m[..., k]
    return torch.stack(out, -1)

N_ACTIONS = 24  # 6 die values x 4 pieces


class VecLudo:
    def __init__(self, n: int, device="cuda", record_rolls: bool = False):
        self.n = n
        self.device = torch.device(device)
        dev = self.device
        self.pos = torch.full((n, 2, 4), -1, dtype=torch.long, device=dev)   # each player's own frame
        self.dice = torch.zeros((n, 6), dtype=torch.long, device=dev)
        self.turn = torch.zeros(n, dtype=torch.long, device=dev)
        self.done = torch.zeros(n, dtype=torch.bool, device=dev)
        self.winner = torch.full((n,), -1, dtype=torch.long, device=dev)
        self.safe = torch.zeros(57, dtype=torch.bool, device=dev)
        self.safe[list(SAFE_SQUARES)] = True
        self.ar = torch.arange(n, device=dev)
        self.roll_log: list | None = [] if record_rolls else None  # rolls of env 0, for tests

    # ------------------------------------------------------------ dice
    def _roll(self, mask: torch.Tensor) -> None:
        """Add a fresh roll (1-3 dice; three 6s give nothing) to envs in ``mask``."""
        r = torch.randint(1, 7, (self.n, 3), device=self.device)
        t2 = mask & (r[:, 0] == 6)
        t3 = t2 & (r[:, 1] == 6)
        forfeit = t3 & (r[:, 2] == 6)
        take = torch.stack([mask, t2, t3], 1) & ~forfeit.unsqueeze(1)
        self.dice.scatter_add_(1, r - 1, take.long())
        if self.roll_log is not None and bool(mask[0]):
            row = r[0].tolist()
            self.roll_log.append([] if bool(forfeit[0]) else row[: 1 + int(t2[0]) + int(t3[0])])

    def _change_turn(self, mask: torch.Tensor) -> None:
        self.turn = torch.where(mask, 1 - self.turn, self.turn)
        self.dice *= (~mask).long().unsqueeze(1)
        self._roll(mask)

    # ------------------------------------------------------------ API
    def reset(self, mask: torch.Tensor | None = None, settle: bool = True) -> None:
        mask = torch.ones(self.n, dtype=torch.bool, device=self.device) if mask is None else mask
        m3 = mask.view(-1, 1, 1)
        self.pos = torch.where(m3, torch.full_like(self.pos, -1), self.pos)
        self.dice *= (~mask).long().unsqueeze(1)
        self.turn = torch.where(mask, torch.zeros_like(self.turn), self.turn)
        self.done = self.done & ~mask
        self.winner = torch.where(mask, torch.full_like(self.winner, -1), self.winner)
        self._roll(mask)
        if settle:
            self.settle()

    def mover_view(self):
        """(my pieces, opponent pieces, dice) from the point of view of the player to move."""
        t = self.turn
        return self.pos[self.ar, t], self.pos[self.ar, 1 - t], self.dice

    def legal(self) -> torch.Tensor:
        me, _, dice = self.mover_view()
        return legal_mask(me, dice) & ~self.done.unsqueeze(1)

    def settle(self, max_iter: int = 1000) -> None:
        """Pass the turn wherever the player to move has no legal move (eager; syncs)."""
        for _ in range(max_iter):
            stuck = ~self.done & ~self.legal().any(1)
            if not bool(stuck.any()):
                return
            self._change_turn(stuck)
        raise RuntimeError("settle did not converge")

    def tick(self, action: torch.Tensor, legal: torch.Tensor | None = None) -> torch.Tensor:
        """One batched update: every live env with a legal move plays ``action``,
        every live env without one passes. Returns the mask of envs that moved."""
        legal = self.legal() if legal is None else legal
        has = legal.any(1)
        moved = has & ~self.done
        passed = ~has & ~self.done
        self._apply(action, moved)
        self._change_turn(passed)
        return moved

    def step(self, action: torch.Tensor, active: torch.Tensor) -> None:
        """Apply ``action`` where ``active`` (moves must be legal), then settle (eager API)."""
        self._apply(action, active)
        self.settle()

    # ------------------------------------------------------------ rules
    def _apply(self, action: torch.Tensor, active: torch.Tensor) -> None:
        t = self.turn
        a = action.clamp(0, 23)
        v, p = a // 4 + 1, a % 4
        self.dice.scatter_add_(1, (v - 1).unsqueeze(1), -active.long().unsqueeze(1))

        me = self.pos[self.ar, t]
        opp = self.pos[self.ar, 1 - t]
        old = me.gather(1, p.unsqueeze(1)).squeeze(1)
        new = torch.where(old == -1, torch.zeros_like(old), old + v)
        new = torch.where(active, new, old)
        me = me.scatter(1, p.unsqueeze(1), new.unsqueeze(1))

        # capture: my square in the opponent's frame; only one piece is sent home
        q = torch.where(new <= 24, new + 26, new - 26)
        hittable = active & (new >= 0) & (new <= 50) & (new != 25) & ~self.safe[q.clamp(0, 56)]
        match = (opp == q.unsqueeze(1)) & hittable.unsqueeze(1)
        opp = torch.where(first_true(match), torch.full_like(opp, -1), opp)
        captured = match.any(1)

        pos = self.pos.clone()
        pos[self.ar, t] = me
        pos[self.ar, 1 - t] = opp
        self.pos = pos

        home = active & (new == 56)
        win = active & (me == 56).all(1)
        bonus = captured | (home & ~win)
        out_of_dice = active & ~captured & ~win & ~home & (self.dice.sum(1) == 0)

        self.done = self.done | win
        self.winner = torch.where(win, t, self.winner)
        self._roll(bonus)
        self._change_turn(out_of_dice)


def legal_mask(me: torch.Tensor, dice: torch.Tensor) -> torch.Tensor:
    """[B,24] legal (die value, piece) moves for pieces ``me`` [B,4] and dice counts [B,6]."""
    v = torch.arange(1, 7, device=me.device).view(1, 6, 1)
    have = dice.unsqueeze(2) > 0
    m = me.unsqueeze(1)
    ok = have & (((m == -1) & (v == 6)) | ((m >= 0) & (m + v <= 56)))
    return ok.reshape(me.shape[0], 24)
