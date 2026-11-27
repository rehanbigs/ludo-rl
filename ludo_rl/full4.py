"""A 4-player network that sees the whole table at once (trained from scratch).

``SeatedActorCritic`` (ludo_rl/multi.py) reads the board as separate "me against rival k" pairs
in the 2-player frame. This network reads every piece of every player in one vector, in true
positions, so it can represent how the rivals affect each other and who is really ahead.

Input (``encode_full4``), from the point of view of the player to move, 246 numbers:
  me              58  yard, my track squares 0-50, home column 51-55, finished (0.5 per piece)
  rival k (x3)    59  yard, the 52 track squares in MY numbering, their home column, finished;
                      rivals in turn order (rival 1 moves right after me)
  dice             6  0.5 x count of each value still to play
  bonus            1  this position was reached by a move that earns another roll
  progress         4  true distance travelled (sum of position + 1) / 228: me, then rivals 1-3

It takes the same inputs as ``SeatedActorCritic`` (rivals in the networks' frame, see
``VecLudoN.view``), so it plays and trains through the same code. With 4 players rival k
starts 13k squares after me, which recovers each rival piece's true square and progress.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ludo_rl.afterstate import _mlp
from ludo_rl.multi import CELL25, MAX_RIVALS, apply_moves_view

FULL4_DIM = 58 + 3 * 59 + 6 + 1 + 4


def rival_squares(riv):
    """rivals [..., 3, 4] in the networks' frame -> (my-numbering square or -1 [..,3,4], on_track)."""
    track = ((riv >= 0) & (riv <= 50)) | (riv == CELL25)
    sq = torch.where(riv == CELL25, torch.full_like(riv, 25), (riv + 26) % 52)
    return torch.where(track, sq, torch.full_like(riv, -1)), track


def rival_progress(riv):
    """True positions of the rival pieces [..., 3, 4] (-1 yard, 0-50 track, 51-56 home), 4 players."""
    sq, track = rival_squares(riv)
    off = 13 * torch.arange(1, MAX_RIVALS + 1, device=riv.device).view(*[1] * (riv.dim() - 2), MAX_RIVALS, 1)
    return torch.where(track, (sq - off) % 52, riv)


def encode_full4(me, riv, dice, bonus):
    """me [..., 4], rivals [..., 3, 4] (networks' frame), dice [..., 6], bonus [...] -> [..., 246]."""
    shp = me.shape[:-1]
    out = torch.zeros(*shp, FULL4_DIM, device=me.device)
    half = lambda x: torch.full(x.shape, 0.5, device=me.device)  # noqa: E731
    out[..., :58].scatter_add_(-1, (me + 1).clamp(0, 57), half(me))
    sq, track = rival_squares(riv)
    b = torch.where(track, 1 + sq, torch.where(riv < 0, torch.zeros_like(riv),
                                               torch.where(riv <= 55, 53 + (riv - 51), torch.full_like(riv, 58))))
    b = b + 58 + 59 * torch.arange(MAX_RIVALS, device=me.device).view(*[1] * len(shp), MAX_RIVALS, 1)
    flat = b.flatten(-2)
    out[..., :58 + 3 * 59].scatter_add_(-1, flat, half(flat))
    o = 58 + 3 * 59
    out[..., o:o + 6] = dice.float() * 0.5
    out[..., o + 6] = bonus.float()
    out[..., o + 7] = (me + 1).sum(-1).float() / 228
    out[..., o + 8:o + 11] = (rival_progress(riv) + 1).sum(-1).float() / 228
    return out


def potential_true4(me, riv):
    """True race lead against the leading rival, in [-1, 1] (shaping potential)."""
    mine = (me + 1).sum(-1).float()
    theirs = (rival_progress(riv) + 1).sum(-1).float().max(-1).values
    return (mine - theirs) / 228.0


class FullActorCritic(nn.Module):
    """Afterstate actor-critic over the whole 4-player table. Same interface as SeatedActorCritic."""

    kind = "full4"

    def __init__(self, hidden: int = 256, layers: int = 2):
        super().__init__()
        self.hidden, self.layers = hidden, layers
        self.actor = _mlp(FULL4_DIM, hidden, 1, layers, 0.01)
        self.critic = _mlp(FULL4_DIM, hidden, 1, layers, 1.0)

    def logits(self, me, rivals, present, dice, mask):
        b, c = mask.nonzero(as_tuple=True)
        flat = rivals.reshape(rivals.shape[0], -1)
        me2, opp2, d2, bonus = apply_moves_view(me[b], flat[b], dice[b], c)
        s = self.actor(encode_full4(me2, opp2.view(-1, MAX_RIVALS, 4), d2, bonus)).squeeze(-1).float()
        out = torch.full(mask.shape, -1e9, device=mask.device)
        out[b, c] = s
        return out

    def value(self, me, rivals, present, dice):
        nob = torch.zeros(me.shape[0], dtype=torch.bool, device=me.device)
        return self.critic(encode_full4(me, rivals, dice, nob)).squeeze(-1).float()

    def evaluate(self, me, rivals, present, dice, mask, action):
        dist = torch.distributions.Categorical(logits=self.logits(me, rivals, present, dice, mask))
        return dist.log_prob(action), dist.entropy(), self.value(me, rivals, present, dice)
