"""Ludo with 3 or 4 players, batched on the GPU, and ways to play it with the 2-player networks.

Rules: those of ``ludo_rl.game`` (and ``gpu_env.VecLudo``) extended to more colours, exactly as
in the web player (``web/js/ludo.js``):

* colours sit on the 52-cell loop at offsets ``SEATINGS[players]`` (red 0, green 13, yellow 26,
  blue 39; two players are red and yellow) and move in that turn order;
* safe cells are the four starts and four stars (``SAFE_CELLS``, the same seen from every start);
* landing on an opponent piece outside a safe cell sends one piece home: the first found in turn
  order after the mover; a capture or a piece reaching home earns another roll;
* the first colour with all four pieces home wins and the game ends.
With two players this is exactly the 2-player game.

The networks were trained on "me against one opponent" (``afterstate.encode``). An agent's
**view** in an N-player game lists each opponent's pieces in the frame the networks know: a piece
on loop cell c (counted from the mover's start) appears where a 2-player opponent on cell c would
be, ``(c + 26) % 52``. Cell 25 is the one cell a 2-player opponent can never reach; a piece there
is marked ``CELL25`` and encoded halfway between its two neighbours. Two ways to use a view:

* ``merged``  - every opponent is part of one opponent with 4(N-1) pieces (progress: the leader's);
* ``experts`` - each move's result is scored against every opponent separately, as a true
                2-player position, and the scores are combined (policies: logits summed, i.e. the
                policies multiplied; value networks: the worst rival, or ``experts_mean`` the mean).

Measured in docs/multiplayer.md: ``experts`` is clearly better for policies, ``experts_mean`` for
value networks (the worst-rival rule plays badly). The web player uses those two.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ludo_rl.afterstate import ENC_DIM, first_true

SEATINGS = {2: (0, 26), 3: (0, 13, 26), 4: (0, 13, 26, 39)}
COLOURS = {2: ("red", "yellow"), 3: ("red", "green", "yellow"), 4: ("red", "green", "yellow", "blue")}
SAFE_CELLS = (0, 8, 13, 21, 26, 34, 39, 47)
CELL25 = 100


def _table(values, n, device):
    t = torch.zeros(n, dtype=torch.bool, device=device)
    t[list(values)] = True
    return t


class VecLudoN:
    """``n`` games of ``players``-player Ludo stepped at once (see ``gpu_env.VecLudo``)."""

    def __init__(self, n: int, players: int, device="cuda", pieces_out: int = 0, record_rolls: bool = False):
        self.n, self.players = n, players
        self.roll_log: list | None = [] if record_rolls else None  # rolls of game 0, for parity fixtures
        self.device = dev = torch.device(device)
        self.starts = torch.tensor(SEATINGS[players], device=dev)
        self.pos = torch.full((n, players, 4), -1, dtype=torch.long, device=dev)
        self.pos[:, :, :pieces_out] = 0
        self.dice = torch.zeros((n, 6), dtype=torch.long, device=dev)
        self.turn = torch.zeros(n, dtype=torch.long, device=dev)
        self.done = torch.zeros(n, dtype=torch.bool, device=dev)
        self.winner = torch.full((n,), -1, dtype=torch.long, device=dev)
        self.safe_cell = _table(SAFE_CELLS, 52, dev)
        self.ar = torch.arange(n, device=dev)
        self.captures = torch.zeros(n, dtype=torch.long, device=dev)
        self._roll(torch.ones(n, dtype=torch.bool, device=dev))

    def reset(self, mask):
        """Start new games where ``mask`` (standard start, red to move)."""
        m3 = mask.view(-1, 1, 1)
        self.pos = torch.where(m3, torch.full_like(self.pos, -1), self.pos)
        self.dice *= (~mask).long().unsqueeze(1)
        self.turn = torch.where(mask, torch.zeros_like(self.turn), self.turn)
        self.done = self.done & ~mask
        self.winner = torch.where(mask, torch.full_like(self.winner, -1), self.winner)
        self._roll(mask)

    def _roll(self, mask):
        r = torch.randint(1, 7, (self.n, 3), device=self.device)
        t2 = mask & (r[:, 0] == 6)
        t3 = t2 & (r[:, 1] == 6)
        forfeit = t3 & (r[:, 2] == 6)
        take = torch.stack([mask, t2, t3], 1) & ~forfeit.unsqueeze(1)
        self.dice.scatter_add_(1, r - 1, take.long())
        if self.roll_log is not None and bool(mask[0]):
            row = r[0].tolist()
            self.roll_log.append([] if bool(forfeit[0]) else row[: 1 + int(t2[0]) + int(t3[0])])

    def _change_turn(self, mask):
        self.turn = torch.where(mask, (self.turn + 1) % self.players, self.turn)
        self.dice *= (~mask).long().unsqueeze(1)
        self._roll(mask)

    def view(self):
        """(my pieces [n,4], opponents [n, players-1, 4] in the networks' frame, dice [n,6])."""
        t = self.turn
        me = self.pos[self.ar, t]
        rivals = []
        for k in range(1, self.players):
            o = (t + k) % self.players
            p = self.pos[self.ar, o]
            c = (p + (self.starts[o] - self.starts[t]).unsqueeze(1)) % 52
            virt = torch.where(c == 25, torch.full_like(c, CELL25), (c + 26) % 52)
            rivals.append(torch.where((p >= 0) & (p <= 50), virt, p))
        return me, torch.stack(rivals, 1), self.dice

    def legal(self):
        from ludo_rl.gpu_env import legal_mask

        return legal_mask(self.pos[self.ar, self.turn], self.dice) & ~self.done.unsqueeze(1)

    def tick(self, action, legal):
        has = legal.any(1)
        moved, passed = has & ~self.done, ~has & ~self.done
        self._apply(action, moved)
        self._change_turn(passed)

    def _apply(self, action, active):
        t = self.turn
        a = action.clamp(0, 23)
        v, p = a // 4 + 1, a % 4
        self.dice.scatter_add_(1, (v - 1).unsqueeze(1), -active.long().unsqueeze(1))
        pos = self.pos.clone()
        me = pos[self.ar, t]
        old = me.gather(1, p.unsqueeze(1)).squeeze(1)
        new = torch.where(old == -1, torch.zeros_like(old), old + v)
        new = torch.where(active, new, old)
        me = me.scatter(1, p.unsqueeze(1), new.unsqueeze(1))
        pos[self.ar, t] = me

        cell = (new + self.starts[t]) % 52
        open_ = active & (new >= 0) & (new <= 50) & ~self.safe_cell[cell]
        captured = torch.zeros_like(active)
        for k in range(1, self.players):
            o = (t + k) % self.players
            opp = pos[self.ar, o]
            oc = (opp + self.starts[o].unsqueeze(1)) % 52
            match = (opp >= 0) & (opp <= 50) & (oc == cell.unsqueeze(1)) & (open_ & ~captured).unsqueeze(1)
            pos[self.ar, o] = torch.where(first_true(match), torch.full_like(opp, -1), opp)
            captured = captured | match.any(1)
        self.pos = pos
        self.captures += captured.long()

        home = active & (new == 56)
        win = active & (me == 56).all(1)
        bonus = captured | (home & ~win)
        out_of_dice = active & ~captured & ~win & ~home & (self.dice.sum(1) == 0)
        self.done = self.done | win
        self.winner = torch.where(win, t, self.winner)
        self._roll(bonus)
        self._change_turn(out_of_dice)


# ------------------------------------------------------------------ views for the networks
def encode_view(me, opp, dice, bonus):
    """``afterstate.encode`` for opponents given in the networks' frame (any multiple of 4
    pieces, ``CELL25`` allowed). Identical to ``encode`` for one ordinary opponent."""
    shp = me.shape[:-1]
    out = torch.zeros(*shp, ENC_DIM, device=me.device)
    out[..., :58].scatter_add_(-1, (me + 1).clamp(0, 57), torch.full(me.shape, 0.5, device=me.device))
    c25 = opp == CELL25
    b = torch.where(opp < 0, torch.zeros_like(opp),
                    torch.where(opp <= 50, 1 + (opp + 26) % 52,
                                torch.where(opp <= 55, 53 + (opp - 51), torch.full_like(opp, 58))))
    w = torch.full(opp.shape, 0.5, device=me.device)
    out[..., 58:117].scatter_add_(-1, torch.where(c25, torch.full_like(b, 25), b), torch.where(c25, 0.25, w))
    out[..., 58:117].scatter_add_(-1, torch.where(c25, torch.full_like(b, 27), b), torch.where(c25, 0.25, torch.zeros_like(w)))
    out[..., 117:123] = dice.float() * 0.5
    out[..., 123] = bonus.float()
    out[..., 124] = (me + 1).sum(-1).float() / 228
    prog = (torch.where(c25, torch.full_like(opp, 51), opp) + 1).view(*shp, -1, 4).sum(-1).float() / 228
    out[..., 125] = prog.max(-1).values
    return out


def apply_moves_view(me, opp, dice, action):
    """``afterstate.apply_moves`` for a view: opp [K, 4M] (networks' frame, ``CELL25`` allowed).
    Captures the first matching piece in turn order, as the engine does."""
    v, p = action // 4 + 1, action % 4
    old = me.gather(1, p.unsqueeze(1)).squeeze(1)
    new = torch.where(old == -1, torch.zeros_like(old), old + v).clamp(max=56)
    me2 = me.scatter(1, p.unsqueeze(1), new.unsqueeze(1))
    q = torch.where(new <= 24, new + 26, new - 26)
    safe = _table(SAFE_CELLS, 52, me.device)
    track = (new >= 0) & (new <= 50)
    open_ = track & ~safe[new.clamp(0, 51)]          # the same set from every start
    target = torch.where(new == 25, torch.full_like(q, CELL25), q)
    match = (opp == target.unsqueeze(1)) & open_.unsqueeze(1)
    opp2 = torch.where(first_true(match), torch.full_like(opp, -1), opp)
    captured = match.any(1)
    dice2 = (dice - F.one_hot(v - 1, 6)).clamp(min=0)
    won = (me2 == 56).all(1)
    return me2, opp2, dice2, captured | (~won & (new == 56))


class MultiAgent:
    """A 2-player network playing an N-player game. ``mode``: merged | experts | experts_mean."""

    def __init__(self, model, mode="experts", greedy=True):
        self.model, self.mode, self.greedy = model, mode, greedy
        self.policy = model.kind in ("afterstate", "seated", "full4")

    def _net(self, enc):
        if self.policy:
            return self.model.actor(enc).squeeze(-1).float()
        return torch.tanh(self.model.net(enc).squeeze(-1).float())

    @torch.no_grad()
    def act(self, me, rivals, dice, mask):
        if self.model.kind in ("seated", "full4"):  # learned: no combination rule needed
            riv, present = pad_rivals(rivals)
            out = self.model.logits(me, riv, present, dice, mask)
            if self.greedy:
                return (out + 1e-6 * torch.rand_like(out)).argmax(1)
            return torch.distributions.Categorical(logits=out).sample()
        b, c = mask.nonzero(as_tuple=True)
        flat = rivals.reshape(rivals.shape[0], -1)
        me2, opp2, d2, bonus = apply_moves_view(me[b], flat[b], dice[b], c)
        if self.mode == "merged":
            s = self._net(encode_view(me2, opp2, d2, bonus))
        else:
            per = torch.stack([self._net(encode_view(me2, opp2[:, 4 * k: 4 * k + 4], d2, bonus))
                               for k in range(rivals.shape[1])], 1)
            if self.policy:
                s = per.sum(1)
            else:
                s = per.mean(1) if self.mode == "experts_mean" else per.min(1).values
        if not self.policy:
            s = torch.where((me2 == 56).all(1), torch.ones_like(s), s)
        out = torch.full(mask.shape, -1e9, device=mask.device)
        out[b, c] = s
        if self.greedy or not self.policy:
            return (out + 1e-6 * torch.rand_like(out)).argmax(1)
        return torch.distributions.Categorical(logits=out).sample()


def heuristic_multi(me, rivals, mask):
    """``train_gpu.heuristic_actions`` seeing every opponent (safe = starts, stars, home column)."""
    dev = me.device
    v = torch.arange(1, 7, device=dev).repeat_interleave(4)
    p = torch.arange(4, device=dev).repeat(6)
    cur = me[:, p]
    target = cur + v
    opp = rivals.reshape(rivals.shape[0], -1)
    loc = torch.where(opp == CELL25, torch.full_like(opp, 25), (opp + 26) % 52)
    loc = torch.where((opp == CELL25) | ((opp >= 0) & (opp <= 50)), loc, torch.full_like(opp, -100))
    safe = _table(SAFE_CELLS, 52, dev)
    issafe = lambda x: (x > 50) | safe[x.clamp(0, 51)]  # noqa: E731
    tsafe, csafe = issafe(target), issafe(cur) & (cur >= 0)
    hit = (loc.unsqueeze(1) == target.unsqueeze(2)).any(2)
    gap = target.unsqueeze(2) - loc.unsqueeze(1)
    danger = ((gap > 0) & (gap <= 6)).any(2)
    on = (cur >= 0).float()
    score = 60.0 * (cur == -1).float() + on * (
        200.0 * (target == 56).float() + 150.0 * (hit & ~tsafe).float() + 50.0 * (tsafe & ~csafe).float()
        + 0.5 * target.float() - 30.0 * (csafe & ~tsafe).float() - 20.0 * danger.float())
    score = score + 2.0 * torch.rand_like(score)
    return score.masked_fill(~mask, -1e9).argmax(1)


@torch.no_grad()
def play(agents, players: int, games: int, device, pieces_out: int = 0, amp: bool = True):
    """``agents``: one per seat, each a MultiAgent, "heuristic" or "random". Agent j sits in seat
    (j + g) % players in game g, so every agent plays every seat equally. Returns win rates."""
    assert len(agents) == players
    env = VecLudoN(games, players, device, pieces_out)
    rot = torch.arange(games, device=device) % players
    for i in range(100_000):
        if i % 32 == 0 and bool(env.done.all()):
            break
        me, rivals, dice = env.view()
        mask = env.legal()
        who = (env.turn - rot) % players               # which agent is to move in each game
        action = torch.zeros(games, dtype=torch.long, device=device)
        for j, ag in enumerate(agents):
            rows = (who == j) & mask.any(1)
            idx = rows.nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                continue
            m = mask[idx]
            if ag == "heuristic":
                a = heuristic_multi(me[idx], rivals[idx], m)
            elif ag == "random":
                a = torch.multinomial(m.float(), 1).squeeze(1)
            else:
                with torch.autocast("cuda", torch.bfloat16, enabled=amp and device.type == "cuda"):
                    a = ag.act(me[idx], rivals[idx], dice[idx], m)
            action[idx] = a
        env.tick(action, mask)
    if not bool(env.done.all()):
        raise RuntimeError("games did not finish")
    agent_won = (env.winner - rot) % players
    return [(agent_won == j).float().mean().item() for j in range(players)], env.captures.float().mean().item()


# ------------------------------------------------------------------ one network for 2-4 players
PAIR_DIM = ENC_DIM + 6          # a 2-player encoding + how many turns until this rival moves (3) + players (3)
MAX_RIVALS = 3


def encode_pair(me, opp, dice, bonus):
    """``afterstate.encode`` of me against one rival given in the networks' frame. A rival on
    cell 25 (unreachable in 2-player games) gets its own input, which starts as the average of its
    two neighbours' (see ``SeatedActorCritic.from_2p``)."""
    shp = me.shape[:-1]
    out = torch.zeros(*shp, ENC_DIM, device=me.device)
    out[..., :58].scatter_add_(-1, (me + 1).clamp(0, 57), torch.full(me.shape, 0.5, device=me.device))
    c25 = opp == CELL25
    b = torch.where(c25, torch.full_like(opp, 26),
                    torch.where(opp < 0, torch.zeros_like(opp),
                                torch.where(opp <= 50, 1 + (opp + 26) % 52,
                                            torch.where(opp <= 55, 53 + (opp - 51), torch.full_like(opp, 58)))))
    out[..., 58:117].scatter_add_(-1, b, torch.full(opp.shape, 0.5, device=me.device))
    out[..., 117:123] = dice.float() * 0.5
    out[..., 123] = bonus.float()
    out[..., 124] = (me + 1).sum(-1).float() / 228
    out[..., 125] = (torch.where(c25, torch.full_like(opp, 51), opp) + 1).sum(-1).float() / 228
    return out


def pad_rivals(rivals):
    """[n, players-1, 4] in turn order -> ([n, 3, 4] padded with empty yards, present [n, 3])."""
    n, k, _ = rivals.shape
    present = torch.arange(MAX_RIVALS, device=rivals.device).expand(n, -1) < k
    if k < MAX_RIVALS:
        rivals = torch.cat([rivals, torch.full((n, MAX_RIVALS - k, 4), -1, dtype=rivals.dtype, device=rivals.device)], 1)
    return rivals, present


def _trunk(i, h, layers):
    mods, d = [], i
    for _ in range(layers):
        mods += [nn.Linear(d, h), nn.LayerNorm(h), nn.SiLU()]
        d = h
    return nn.Sequential(*mods)


class _SetHead(nn.Module):
    """Scores a position from its rivals. The same layers read (me, rival k) for every rival;
    a learned attention decides how much each rival counts and a learned mixer combines them.
    ``total``: the actor adds up the rivals' contributions (K x weighted mean), the critic averages."""

    def __init__(self, hidden, layers, total):
        super().__init__()
        self.total = total
        self.trunk = _trunk(PAIR_DIM, hidden, layers)
        self.out = nn.Linear(hidden, 1)
        self.attn = nn.Linear(hidden, 1)
        self.mix = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        for m in (self.attn, self.mix[2]):     # start as "every rival counts the same, no mixing"
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x, present):
        # the shared layers run only on real rivals (a 2-player row has one, not three)
        b, k = present.nonzero(as_tuple=True)
        hp = self.trunk(x[b, k])
        h = torch.zeros(*present.shape, hp.shape[-1], dtype=hp.dtype, device=hp.device)
        h[b, k] = hp                                            # [B, 3, H]
        s = self.out(h).squeeze(-1).float()                     # [B, 3]
        w = torch.softmax(self.attn(h).squeeze(-1).float().masked_fill(~present, -1e9), -1)
        k = present.sum(-1).float()
        pooled = (w * s).sum(-1) * (k if self.total else 1.0)
        pm = present.unsqueeze(-1)
        hmean = ((h * pm).sum(1) / k.unsqueeze(-1)).to(h.dtype)
        hmax = h.masked_fill(~pm, -1e4).max(1).values
        return pooled + self.mix(torch.cat([hmean, hmax], -1)).squeeze(-1).float(), w


class SeatedActorCritic(nn.Module):
    """Afterstate actor-critic for 2, 3 or 4 players. Inputs: my pieces, up to 3 rivals in turn
    order (networks' frame), dice. With two players it is exactly an ``AfterstateActorCritic``
    once initialised by ``from_2p``."""

    kind = "seated"

    def __init__(self, hidden: int = 256, layers: int = 2):
        super().__init__()
        self.hidden, self.layers = hidden, layers
        self.actor = _SetHead(hidden, layers, total=True)
        self.critic = _SetHead(hidden, layers, total=False)

    @classmethod
    def from_2p(cls, model2p):
        """Start from a 2-player afterstate model: same weights, new inputs at zero."""
        m = cls(model2p.hidden, model2p.layers)
        for head, src in ((m.actor, model2p.actor), (m.critic, model2p.critic)):
            lins = [x for x in src if isinstance(x, nn.Linear)]
            lns = [x for x in src if isinstance(x, nn.LayerNorm)]
            tl = [x for x in head.trunk if isinstance(x, nn.Linear)]
            tn = [x for x in head.trunk if isinstance(x, nn.LayerNorm)]
            with torch.no_grad():
                w = torch.zeros_like(tl[0].weight)
                w[:, :ENC_DIM] = lins[0].weight
                w[:, 58 + 26] = 0.5 * (lins[0].weight[:, 58 + 25] + lins[0].weight[:, 58 + 27])
                tl[0].weight.copy_(w)
                tl[0].bias.copy_(lins[0].bias)
                for a, b in zip(tl[1:], lins[1:-1]):
                    a.weight.copy_(b.weight)
                    a.bias.copy_(b.bias)
                for a, b in zip(tn, lns):
                    a.weight.copy_(b.weight)
                    a.bias.copy_(b.bias)
                head.out.weight.copy_(lins[-1].weight)
                head.out.bias.copy_(lins[-1].bias)
        return m

    def _inputs(self, me, rivals, dice, bonus):
        """me [B,4], rivals [B,3,4] (padded), dice [B,6] -> [B, 3, PAIR_DIM]."""
        B = me.shape[0]
        enc = encode_pair(me.unsqueeze(1).expand(B, MAX_RIVALS, 4), rivals,
                          dice.unsqueeze(1).expand(B, MAX_RIVALS, 6), bonus.unsqueeze(1).expand(B, MAX_RIVALS))
        dist = torch.eye(MAX_RIVALS, device=me.device).expand(B, -1, -1)
        return enc, dist

    def _x(self, me, rivals, dice, bonus, present):
        enc, dist = self._inputs(me, rivals, dice, bonus)
        players = F.one_hot(present.sum(-1) - 1, 3).float().unsqueeze(1).expand(-1, MAX_RIVALS, -1)
        return torch.cat([enc, dist, players], -1)

    def logits(self, me, rivals, present, dice, mask, attention=False):
        b, c = mask.nonzero(as_tuple=True)
        flat = rivals.reshape(rivals.shape[0], -1)
        me2, opp2, d2, bonus = apply_moves_view(me[b], flat[b], dice[b], c)
        s, w = self.actor(self._x(me2, opp2.view(-1, MAX_RIVALS, 4), d2, bonus, present[b]), present[b])
        out = torch.full(mask.shape, -1e9, device=mask.device)
        out[b, c] = s
        if attention:
            wa = torch.zeros(*mask.shape, MAX_RIVALS, device=mask.device)
            wa[b, c] = w
            return out, wa
        return out

    def value(self, me, rivals, present, dice, attention=False):
        nob = torch.zeros(me.shape[0], dtype=torch.bool, device=me.device)
        v, w = self.critic(self._x(me, rivals, dice, nob, present), present)
        return (v, w) if attention else v

    def evaluate(self, me, rivals, present, dice, mask, action):
        dist = torch.distributions.Categorical(logits=self.logits(me, rivals, present, dice, mask))
        return dist.log_prob(action), dist.entropy(), self.value(me, rivals, present, dice)


def potential_multi(me, rivals, present):
    """Race lead against the leading rival, in [-1, 1] (the 2-player shaping potential)."""
    mine = (me + 1).sum(-1).float()
    theirs = (torch.where(rivals == CELL25, torch.full_like(rivals, 51), rivals) + 1).sum(-1).float()
    return (mine - theirs.masked_fill(~present, -1e9).max(-1).values) / 228.0


class SeatedPolicy:
    """Plays a ``SeatedActorCritic`` checkpoint in the reference 2-player engine (ludo_rl.game)."""

    def __init__(self, model: SeatedActorCritic, greedy: bool = False, name: str = "seated"):
        self.model, self.greedy, self.name = model.cpu().eval(), greedy, name

    @classmethod
    def load(cls, path, greedy: bool = False):
        from pathlib import Path

        ck = torch.load(path, map_location="cpu", weights_only=False)
        m = SeatedActorCritic(**ck["model_args"])
        m.load_state_dict(ck["state_dict"])
        return cls(m, greedy, Path(path).stem + (" (greedy)" if greedy else ""))

    @torch.no_grad()
    def get_action(self, state, action_space):
        if not action_space:
            return None
        g0, g1, roll, _, turn = state
        mine, theirs = (g0, g1) if int(turn) == 0 else (g1, g0)
        me = torch.tensor([[g.position for g in mine.gotis]])
        riv, present = pad_rivals(torch.tensor([[[g.position for g in theirs.gotis]]]))
        dice = torch.zeros(1, 6, dtype=torch.long)
        for r in roll:
            dice[0, r - 1] += 1
        mask = torch.zeros(1, 24, dtype=torch.bool)
        for di, p in action_space:
            mask[0, (roll[di] - 1) * 4 + p] = True
        logits = self.model.logits(me, riv, present, dice, mask)
        a = int(logits.argmax(-1)) if self.greedy else int(torch.distributions.Categorical(logits=logits).sample())
        v, p = a // 4 + 1, a % 4
        for di, pp in action_space:
            if pp == p and roll[di] == v:
                return (di, pp)
        return action_space[0]
