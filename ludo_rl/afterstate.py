"""Afterstate actor-critic: the policy scores the position each legal move leads to.

Why: in Ludo a move's result is fully known before the dice roll again, so
"which position do I want to be in" is the natural thing to learn. Scoring
afterstates gives the network the consequences of every (die, piece) choice
directly, treats the four pieces symmetrically (two pieces on the same square
produce the same afterstate, hence the same score), and lets the agent pick
which die to use. The critic values the position before the move.

Board encoding (from the point of view of the player to move), 126 numbers:
  my pieces       58  occupancy of yard, track 0..50, home column 51..55, finished
  opponent pieces 59  occupancy of yard, the 52 loop squares (in my numbering),
                      their home column (5) and finished
  pending dice     6  count of each die value
  bonus roll       1  this move earns another roll (capture / piece home)
  progress         2  total pips travelled, mine and theirs
All of the opponent's progress is visible (the old 82-dim encoder showed
pieces in the opponent's home column as "in the yard").
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from ludo_rl.game import SAFE_SQUARES

ENC_DIM = 58 + 59 + 6 + 1 + 2
_SAFE_LIST = list(SAFE_SQUARES)


def _safe_table(device):
    t = torch.zeros(57, dtype=torch.bool, device=device)
    t[_SAFE_LIST] = True
    return t


def _bins(idx: torch.Tensor, n: int) -> torch.Tensor:
    """Occupancy histogram over the last dim (4 pieces) -> [..., n], 0.5 per piece."""
    out = torch.zeros(*idx.shape[:-1], n, device=idx.device)
    return out.scatter_add_(-1, idx, torch.full(idx.shape, 0.5, device=idx.device))


def encode(me: torch.Tensor, opp: torch.Tensor, dice: torch.Tensor, bonus: torch.Tensor) -> torch.Tensor:
    """me/opp [...,4] positions (own frames), dice [...,6] counts, bonus [...] -> [..., ENC_DIM]."""
    me_bins = _bins((me + 1).clamp(0, 57), 58)
    opp_bin = torch.where(
        opp < 0, torch.zeros_like(opp),
        torch.where(opp <= 50, 1 + (opp + 26) % 52, torch.where(opp <= 55, 53 + (opp - 51), torch.full_like(opp, 58))),
    )
    opp_bins = _bins(opp_bin, 59)
    prog = torch.stack([(me + 1).sum(-1), (opp + 1).sum(-1)], -1).float() / 228.0
    return torch.cat([me_bins, opp_bins, dice.float() * 0.5, bonus.float().unsqueeze(-1), prog], -1)


def first_true(m: torch.Tensor) -> torch.Tensor:
    """Keep only the first True along the last dim (size 4); cheaper than cumsum on GPU."""
    seen = m[..., 0]
    out = [seen]
    for k in range(1, m.shape[-1]):
        out.append(m[..., k] & ~seen)
        seen = seen | m[..., k]
    return torch.stack(out, -1)


def apply_moves(me: torch.Tensor, opp: torch.Tensor, dice: torch.Tensor, action: torch.Tensor):
    """Result of one move per row: me/opp [K,4], dice [K,6], action [K] -> (me', opp', dice', bonus).

    Illegal moves produce clamped garbage; callers only pass (or keep) legal ones.
    """
    v, p = action // 4 + 1, action % 4
    old = me.gather(1, p.unsqueeze(1)).squeeze(1)
    new = torch.where(old == -1, torch.zeros_like(old), old + v).clamp(max=56)
    me2 = me.scatter(1, p.unsqueeze(1), new.unsqueeze(1))
    q = torch.where(new <= 24, new + 26, new - 26)
    hittable = (new >= 0) & (new <= 50) & (new != 25) & ~_safe_table(me.device)[q.clamp(0, 56)]
    match = (opp == q.unsqueeze(1)) & hittable.unsqueeze(1)
    opp2 = torch.where(first_true(match), torch.full_like(opp, -1), opp)
    captured = match.any(1)
    dice2 = (dice - F.one_hot(v - 1, 6)).clamp(min=0)
    won = (me2 == 56).all(1)
    bonus = captured | (~won & (new == 56))
    return me2, opp2, dice2, bonus


def afterstates(me: torch.Tensor, opp: torch.Tensor, dice: torch.Tensor):
    """All 24 candidate moves (dense). Returns me', opp', dice', bonus' shaped [B,24,...]."""
    B = me.shape[0]
    a = torch.arange(24, device=me.device).repeat(B)
    r = lambda x: x.repeat_interleave(24, 0)  # noqa: E731
    out = apply_moves(r(me), r(opp), r(dice), a)
    return tuple(x.view(B, 24, *x.shape[1:]) for x in out)


def potential(me: torch.Tensor, opp: torch.Tensor) -> torch.Tensor:
    """Race lead in [-1, 1]: (my pips - opponent pips) / 228. Used for potential-based shaping."""
    return ((me + 1).sum(-1) - (opp + 1).sum(-1)).float() / 228.0


def _mlp(i, h, o, layers, out_std):
    mods, d = [], i
    for _ in range(layers):
        lin = nn.Linear(d, h)
        nn.init.orthogonal_(lin.weight, np.sqrt(2))
        nn.init.zeros_(lin.bias)
        mods += [lin, nn.LayerNorm(h), nn.SiLU()]
        d = h
    out = nn.Linear(d, o)
    nn.init.orthogonal_(out.weight, out_std)
    nn.init.zeros_(out.bias)
    return nn.Sequential(*mods, out)


class AfterstateActorCritic(nn.Module):
    kind = "afterstate"

    def __init__(self, hidden: int = 256, layers: int = 2):
        super().__init__()
        self.hidden, self.layers = hidden, layers
        self.actor = _mlp(ENC_DIM, hidden, 1, layers, 0.01)
        self.critic = _mlp(ENC_DIM, hidden, 1, layers, 1.0)

    def logits(self, me, opp, dice, mask):
        """Scores only the legal moves (about 4 of the 24 slots), the rest stay at -1e9."""
        b, c = mask.nonzero(as_tuple=True)
        enc = encode(*apply_moves(me[b], opp[b], dice[b], c))
        out = torch.full(mask.shape, -1e9, device=mask.device)
        out[b, c] = self.actor(enc).squeeze(-1).float()
        return out

    def value(self, me, opp, dice):
        return self.critic(encode(me, opp, dice, torch.zeros(me.shape[:-1], dtype=torch.bool, device=me.device))).squeeze(-1).float()

    def act(self, me, opp, dice, mask, greedy: bool = False):
        logits = self.logits(me, opp, dice, mask)
        dist = Categorical(logits=logits)
        a = logits.argmax(-1) if greedy else dist.sample()
        return a, dist.log_prob(a)

    def evaluate(self, me, opp, dice, mask, action):
        dist = Categorical(logits=self.logits(me, opp, dice, mask))
        return dist.log_prob(action), dist.entropy(), self.value(me, opp, dice)


class AfterstatePolicy:
    """Plays an afterstate checkpoint inside the reference (CPU) engine."""

    def __init__(self, model: AfterstateActorCritic, greedy: bool = False, name: str = "afterstate"):
        self.model = model.cpu().eval()
        self.greedy = greedy
        self.name = name

    @classmethod
    def load(cls, path, greedy: bool = False):
        from pathlib import Path

        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model = AfterstateActorCritic(**ckpt["model_args"])
        model.load_state_dict(ckpt["state_dict"])
        return cls(model, greedy, Path(path).stem + (" (greedy)" if greedy else ""))

    @torch.no_grad()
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
        mask = torch.zeros(1, 24, dtype=torch.bool)
        for di, p in action_space:
            mask[0, (roll[di] - 1) * 4 + p] = True
        a, _ = self.model.act(me, opp, dice, mask, self.greedy)
        v, p = int(a) // 4 + 1, int(a) % 4
        for di, pp in action_space:
            if pp == p and roll[di] == v:
                return (di, pp)
        return action_space[0]
