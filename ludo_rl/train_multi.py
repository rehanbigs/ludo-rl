"""Fine-tune one network for 2, 3 and 4 players with PPO on the GPU (ludo_rl/multi.py).

    python -m ludo_rl.train_multi --minutes 30

Starts from a 2-player afterstate model (``SeatedActorCritic.from_2p``): at step 0 it plays 2-player
games exactly like that model, and 3-4 player games by adding up its view of each rival. Training
then learns how much each rival counts (attention) and how they combine (mixer).

* games with 2, 3 and 4 players run side by side (``envs``), every decision of every seat the
  learner controls is a training sample;
* reward: +1 for the winner, -1/(players-1) for each other player (zero-sum, the 2-player
  +1/-1 when players = 2), plus potential-based shaping on the race lead over the leading rival;
* league per game: all seats self-play, or the learner in one seat against past versions,
  heuristic bots or random players;
* a wall-clock budget (``minutes``, evaluations included); the learning rate anneals over it;
* the best checkpoint by win rate against heuristic bots, summed over 2, 3 and 4 players
  relative to a fair share, is kept as ``best.pt``.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch  # noqa: E402
from torch.distributions import Categorical  # noqa: E402

from ludo_rl.afterstate import AfterstateActorCritic  # noqa: E402
from ludo_rl.multi import (MAX_RIVALS, MultiAgent, SeatedActorCritic, VecLudoN, heuristic_multi, pad_rivals,  # noqa: E402
                           play, potential_multi)

SELF, POOL, HEUR, RAND = 0, 1, 2, 3


@dataclass
class Config:
    name: str = "multi_ft"
    init_from: str = "models/ppo_final.pt"
    minutes: float = 30.0
    envs: dict = field(default_factory=lambda: {2: 4096, 3: 6144, 4: 6144})
    rollout_len: int = 64
    lr: float = 3e-4
    lr_final_frac: float = 0.3
    gamma: float = 0.999
    gae_lambda: float = 0.95
    clip: float = 0.2
    epochs: int = 4
    minibatch_size: int = 32768
    value_coef: float = 0.5
    max_grad_norm: float = 1.0
    target_kl: float = 0.02
    entropy: float = 0.002
    shaping: float = 0.5
    opponents: dict = field(default_factory=lambda: {"self": 0.5, "pool": 0.2, "heuristic": 0.25, "random": 0.05})
    pool_every: int = 10
    pool_size: int = 32
    pool_refresh: int = 5
    eval_every: int = 15
    eval_games: int = 8192
    seed: int = 0
    amp: bool = True
    device: str = "cuda"
    runs_dir: str = "runs"


def _autocast(cfg, dev):
    return torch.autocast("cuda", torch.bfloat16, enabled=cfg.amp and dev.type == "cuda")


class Rollouts:
    """All games of every player count, presented to the network as one batch."""

    def __init__(self, cfg: Config, device):
        self.cfg, self.dev = cfg, device
        self.groups = [VecLudoN(n, p, device) for p, n in sorted(cfg.envs.items())]
        self.N = sum(g.n for g in self.groups)
        self.players = torch.cat([torch.full((g.n,), g.players, device=device) for g in self.groups])
        w = cfg.opponents
        kinds = []
        for g in self.groups:                    # contiguous slices per kind inside every group
            cuts, start = [], 0
            for k, name in ((SELF, "self"), (POOL, "pool"), (HEUR, "heuristic"), (RAND, "random")):
                c = int(round(g.n * w.get(name, 0) / sum(w.values())))
                kinds.append(torch.full((min(c, g.n - start),), k, device=device))
                start += min(c, g.n - start)
            kinds.append(torch.full((g.n - start,), SELF, device=device))
        self.kind = torch.cat(kinds)
        self.ar = torch.arange(self.N, device=device)
        self.learner_seats = torch.zeros(self.N, 4, dtype=torch.bool, device=device)
        self._assign_seats(torch.ones(self.N, dtype=torch.bool, device=device))
        self.last = torch.full((self.N, 4), -1, dtype=torch.long, device=device)
        self.phi_last = torch.zeros(self.N, 4, device=device)
        self.wins = torch.zeros(3, device=device)      # learner wins vs non-self opponents, by players
        self.games = torch.zeros(3, device=device)

    def _assign_seats(self, mask):
        one = torch.floor(torch.rand(self.N, device=self.dev) * self.players).long()
        seats = torch.arange(4, device=self.dev)
        lone = seats.unsqueeze(0) == one.unsqueeze(1)
        every = seats.unsqueeze(0) < self.players.unsqueeze(1)
        new = torch.where((self.kind == SELF).unsqueeze(1), every, lone)
        self.learner_seats = torch.where(mask.unsqueeze(1), new, self.learner_seats)

    def view(self):
        parts = [g.view() for g in self.groups]
        me = torch.cat([p[0] for p in parts])
        riv, pres = zip(*(pad_rivals(p[1]) for p in parts))
        dice = torch.cat([p[2] for p in parts])
        mask = torch.cat([g.legal() for g in self.groups])
        turn = torch.cat([g.turn for g in self.groups])
        return me, torch.cat(riv), torch.cat(pres), dice, mask, turn

    def tick(self, a, mask):
        i = 0
        for g in self.groups:
            g.tick(a[i:i + g.n], mask[i:i + g.n])
            i += g.n

    def finished(self):
        return torch.cat([g.done for g in self.groups]), torch.cat([g.winner for g in self.groups])

    def reset(self, fin):
        i = 0
        for g in self.groups:
            g.reset(fin[i:i + g.n])
            i += g.n
        self._assign_seats(fin)


def collect(R: Rollouts, model, pool_net, has_pool, cfg: Config, buf):
    T, N, dev, ar = cfg.rollout_len, R.N, R.dev, R.ar
    for k in ("rew", "done", "complete"):
        buf[k].zero_()
    R.last.fill_(-1)
    for t in range(T):
        me, riv, pres, dice, mask, turn = R.view()
        has = mask.any(1)
        safe_mask = mask | ~has.unsqueeze(1)
        with torch.no_grad(), _autocast(cfg, dev):
            logits = model.logits(me, riv, pres, dice, safe_mask)
            val = model.value(me, riv, pres, dice)
            pool_a = (Categorical(logits=pool_net.logits(me, riv, pres, dice, safe_mask)).sample()
                      if has_pool else None)
        dist = Categorical(logits=logits)
        a_l = dist.sample()
        a = a_l.clone()
        if has_pool:
            a = torch.where(R.kind == POOL, pool_a, a)
        a = torch.where(R.kind == HEUR, heuristic_multi(me, riv, safe_mask), a)
        a = torch.where(R.kind == RAND, torch.multinomial(safe_mask.float(), 1).squeeze(1), a)
        learner = has & R.learner_seats[ar, turn]
        a = torch.where(learner, a_l, a)

        phi = potential_multi(me, riv, pres)
        prev = R.last[ar, turn]
        close = learner & (prev >= 0)
        pi = prev.clamp(min=0)
        buf["rew"].index_put_((pi, ar), torch.where(close, cfg.shaping * (cfg.gamma * phi - R.phi_last[ar, turn]), 0.0), accumulate=True)
        buf["complete"].index_put_((pi, ar), close.float(), accumulate=True)
        for k, v in (("me", me), ("riv", riv), ("pres", pres), ("dice", dice), ("mask", mask), ("act", a_l),
                     ("logp", dist.log_prob(a_l)), ("val", val), ("valid", learner), ("seat", turn)):
            buf[k][t] = v
        R.last[ar, turn] = torch.where(learner, t, prev)
        R.phi_last[ar, turn] = torch.where(learner, phi, R.phi_last[ar, turn])

        R.tick(a, mask)

        fin, winner = R.finished()
        lose = -1.0 / (R.players.float() - 1)
        for s in range(4):
            end = fin & (R.last[:, s] >= 0)
            li = R.last[:, s].clamp(min=0)
            out = torch.where(winner == s, 1.0, lose) - cfg.shaping * R.phi_last[:, s]
            buf["rew"].index_put_((li, ar), torch.where(end, out, 0.0), accumulate=True)
            buf["done"].index_put_((li, ar), end.float(), accumulate=True)
            buf["complete"].index_put_((li, ar), end.float(), accumulate=True)
        scored = fin & (R.kind != SELF)
        lone_won = R.learner_seats[ar, winner.clamp(min=0)] & scored
        pidx = (R.players - 2).long()
        R.games.index_add_(0, pidx, scored.float())
        R.wins.index_add_(0, pidx, lone_won.float())
        R.last[fin] = -1
        R.phi_last[fin] = 0
        R.reset(fin)


def gae(buf, cfg: Config, N, dev):
    T = cfg.rollout_len
    ar = torch.arange(N, device=dev)
    valid, ok_all = buf["valid"], buf["valid"] & (buf["complete"] > 0)
    adv = torch.zeros_like(buf["rew"])
    next_v = torch.zeros(N, 4, device=dev)
    run = torch.zeros(N, 4, device=dev)
    for t in reversed(range(T)):
        s, v, ok, vt = buf["seat"][t], buf["val"][t], ok_all[t], valid[t]
        nv, gr = next_v[ar, s], run[ar, s]
        nd = 1.0 - buf["done"][t]
        g = buf["rew"][t] + cfg.gamma * nv * nd - v + cfg.gamma * cfg.gae_lambda * nd * gr
        adv[t] = torch.where(ok, g, 0.0)
        run[ar, s] = torch.where(ok, g, torch.where(vt, 0.0, gr))
        next_v[ar, s] = torch.where(vt, v, nv)
    return adv, adv + buf["val"], ok_all


def ppo_update(model, opt, cfg: Config, buf, dev, N):
    adv, ret, ok = gae(buf, cfg, N, dev)
    idx = ok.flatten().nonzero().squeeze(1)
    keys = ("me", "riv", "pres", "dice", "mask", "act", "logp", "val")
    data = {k: buf[k].flatten(0, 1)[idx] for k in keys}
    data["adv"], data["ret"] = adv.flatten()[idx], ret.flatten()[idx]
    n = idx.numel()
    st = {"pg": 0.0, "v": 0.0, "ent": 0.0, "kl": 0.0}
    steps = 0
    for _ in range(cfg.epochs):
        perm = torch.randperm(n, device=dev)
        kls = []
        for i in range(0, n, cfg.minibatch_size):
            j = perm[i:i + cfg.minibatch_size]
            with _autocast(cfg, dev):
                logp, ent, v = model.evaluate(data["me"][j], data["riv"][j], data["pres"][j], data["dice"][j], data["mask"][j], data["act"][j])
            a = data["adv"][j]
            a = (a - a.mean()) / (a.std() + 1e-8)
            lr_ = logp - data["logp"][j]
            ratio = lr_.exp()
            pg = -torch.min(ratio * a, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a).mean()
            vl = 0.5 * (v - data["ret"][j]).pow(2).mean()
            loss = pg + cfg.value_coef * vl - cfg.entropy * ent.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            opt.step()
            with torch.no_grad():
                kl = ((ratio - 1) - lr_).mean()
                kls.append(kl)
                st["pg"] += pg.detach(); st["v"] += vl.detach(); st["ent"] += ent.mean().detach(); st["kl"] += kl
            steps += 1
        if cfg.target_kl and torch.stack(kls).mean().item() > cfg.target_kl:
            break
    out = {k: float(v) / max(steps, 1) for k, v in st.items()}
    out.update(grad_steps=steps, samples=n)
    return out


def save(path, model, meta):
    torch.save({"kind": "seated", "model_args": {"hidden": model.hidden, "layers": model.layers},
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "meta": meta}, path)


def evaluate(model, games, dev):
    model.eval()
    ag = MultiAgent(model)
    res = {p: play([ag] + ["heuristic"] * (p - 1), p, games, dev)[0][0] for p in (2, 3, 4)}
    model.train()
    return res


def train(cfg: Config):
    dev = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed); random.seed(cfg.seed)
    run = Path(cfg.runs_dir) / cfg.name
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(asdict(cfg), indent=1, default=str))
    ck = torch.load(cfg.init_from, map_location=dev, weights_only=False)
    if ck["kind"] == "seated":                         # continue a multiplayer fine-tune
        model = SeatedActorCritic(**ck["model_args"]).to(dev)
        model.load_state_dict(ck["state_dict"])
    else:                                              # start from a 2-player model
        base = AfterstateActorCritic(**ck["model_args"]); base.load_state_dict(ck["state_dict"])
        model = SeatedActorCritic.from_2p(base).to(dev)
    pool_net = SeatedActorCritic(model.hidden, model.layers).to(dev).eval()
    pool, has_pool = [], False
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)
    R = Rollouts(cfg, dev)
    T, N = cfg.rollout_len, R.N
    buf = {"me": torch.zeros(T, N, 4, dtype=torch.long, device=dev),
           "riv": torch.zeros(T, N, MAX_RIVALS, 4, dtype=torch.long, device=dev),
           "pres": torch.zeros(T, N, MAX_RIVALS, dtype=torch.bool, device=dev),
           "dice": torch.zeros(T, N, 6, dtype=torch.long, device=dev),
           "mask": torch.zeros(T, N, 24, dtype=torch.bool, device=dev),
           "act": torch.zeros(T, N, dtype=torch.long, device=dev),
           "seat": torch.zeros(T, N, dtype=torch.long, device=dev),
           "valid": torch.zeros(T, N, dtype=torch.bool, device=dev)}
    for k in ("logp", "val", "rew", "done", "complete"):
        buf[k] = torch.zeros(T, N, device=dev)

    t0 = time.time()
    hist = []
    e0 = evaluate(model, cfg.eval_games, dev)
    score = lambda e: sum(e[p] * p for p in e)  # noqa: E731  (win rate / fair share, summed)
    best = score(e0)
    save(run / "best.pt", model, {"update": 0, "eval": e0})
    hist.append({"update": 0, "minutes": 0, "samples": 0, "eval": e0})
    print(f"start: vs heuristic 2p {100 * e0[2]:.1f}% | 3p {100 * e0[3]:.1f}% | 4p {100 * e0[4]:.1f}%", flush=True)
    upd, samples = 0, 0
    while (time.time() - t0) / 60 < cfg.minutes:
        frac = min(1.0, (time.time() - t0) / 60 / cfg.minutes)
        for g in opt.param_groups:
            g["lr"] = cfg.lr * (1 - (1 - cfg.lr_final_frac) * frac)
        model.eval()
        collect(R, model, pool_net, has_pool, cfg, buf)
        model.train()
        st = ppo_update(model, opt, cfg, buf, dev, N)
        upd += 1
        samples += st["samples"]
        if upd % cfg.pool_every == 0:
            pool.append({k: v.detach().clone() for k, v in model.state_dict().items()})
            pool = pool[-cfg.pool_size:]
        if pool and upd % cfg.pool_refresh == 0:
            pool_net.load_state_dict(random.choice(pool)); has_pool = True
        if upd % cfg.eval_every == 0:
            e = evaluate(model, cfg.eval_games, dev)
            m = (time.time() - t0) / 60
            rec = {**st, "update": upd, "minutes": round(m, 2), "samples": samples, "eval": e}
            hist.append(rec)
            (run / "history.json").write_text(json.dumps(hist, indent=1))
            tag = ""
            if score(e) > best:
                best = score(e); save(run / "best.pt", model, rec); tag = "  (best)"
            print(f"{m:5.1f} min, update {upd}, {samples / 1e6:.0f}M samples: vs heuristic 2p {100 * e[2]:.1f}% | "
                  f"3p {100 * e[3]:.1f}% | 4p {100 * e[4]:.1f}% | kl {st['kl']:.4f} ent {st['ent']:.2f}{tag}", flush=True)
    save(run / "last.pt", model, {"update": upd, "samples": samples})
    print(f"done: {upd} updates, {samples / 1e6:.0f}M samples in {(time.time() - t0) / 60:.1f} min; best -> {run / 'best.pt'}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--name", default="multi_ft")
    ap.add_argument("--envs", type=int, nargs=3, metavar=("N2", "N3", "N4"))
    ap.add_argument("--eval-games", type=int, default=8192)
    ap.add_argument("--init-from", default="models/ppo_final.pt", help="2-player model, or a seated checkpoint to continue")
    ap.add_argument("--lr-final-frac", type=float, default=0.3, help="learning rate at the end, as a fraction of the start")
    a = ap.parse_args(argv)
    cfg = Config(minutes=a.minutes, name=a.name, eval_games=a.eval_games, init_from=a.init_from, lr_final_frac=a.lr_final_frac)
    if a.envs:
        cfg.envs = {2: a.envs[0], 3: a.envs[1], 4: a.envs[2]}
    train(cfg)


if __name__ == "__main__":
    main()
