"""Train one network for 2, 3 and 4 players with PPO on the GPU (ludo_rl/multi.py).

    python -m ludo_rl.train_multi --minutes 30                                   # from ppo_final
    python -m ludo_rl.train_multi --init-from models/ppo_multi.pt --minutes 180 \\
        --reference models/ppo_multi.pt --name multi_long                        # continue, longer

Starting from a 2-player afterstate model (``SeatedActorCritic.from_2p``), step 0 plays 2-player
games exactly like that model and 3-4 player games by adding up its view of each rival; training
then learns how much each rival counts (attention) and how they combine (mixer).

* games with 2, 3 and 4 players run side by side (``envs``);
* every seat of every game gets its own player for the whole game: the learner (current
  network), a past version, a heuristic bot or a random player (``seat_mix``), at least one
  learner per table. Every decision of a learner seat is a training sample;
* reward: +1 for the winner, -1/(players-1) for each other player (zero-sum; the 2-player
  +1/-1), plus potential-based shaping on the race lead over the leading rival;
* each network runs only on the games where one of its seats is to move;
* learning rate constant, then linear decay over the last ``decay_frac`` of the budget;
* checks every ``eval_minutes``: against heuristic bots (2/3/4 players) and, with
  ``--reference``, at 3- and 4-player tables full of the reference model. ``best.pt`` keeps the
  best by the mean of win rate / fair share over those; training stops early when that has not
  improved for ``patience_minutes`` (after ``min_minutes``);
* ``resume.pt`` every few minutes; an interrupted run continues where it stopped.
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
from ludo_rl.full4 import FullActorCritic, potential_true4  # noqa: E402
from ludo_rl.resume import save_resume  # noqa: E402

SELF, POOL, HEUR, RAND, REF = 0, 1, 2, 3, 4
KINDS = ("self", "pool", "heuristic", "random", "reference")
ARCHS = {"seated": SeatedActorCritic, "full4": FullActorCritic}


@dataclass
class Config:
    name: str = "multi_ft"
    init_from: str = "models/ppo_final.pt"   # or "scratch": random weights of ``arch``
    arch: str = "seated"                       # seated (2-4 players) | full4 (4 players, whole table)
    hidden: int = 256                          # size of a network trained from scratch
    layers: int = 2
    reference: str | None = None
    minutes: float = 30.0
    min_minutes: float = 60.0
    patience_minutes: float = 40.0
    envs: dict = field(default_factory=lambda: {2: 4096, 3: 6144, 4: 6144})
    rollout_len: int = 64
    lr: float = 3e-4
    lr_final_frac: float = 0.1
    decay_frac: float = 0.3
    gamma: float = 0.999
    gae_lambda: float = 0.95
    clip: float = 0.2
    epochs: int = 4
    minibatch_size: int = 32768
    value_coef: float = 0.5
    max_grad_norm: float = 1.0
    target_kl: float = 0.02
    entropy: float = 0.002
    entropy_final: float | None = None         # linear schedule over the budget (None: constant)
    shaping: float = 0.5
    seat_mix: dict = field(default_factory=lambda: {"self": 0.6, "pool": 0.2, "heuristic": 0.15, "random": 0.05})
    # "reference" seats are played by the --reference model
    pool_every: int = 10
    pool_size: int = 32
    pool_refresh: int = 5
    eval_minutes: float = 3.5
    eval_games: int = 8192
    resume_minutes: float = 5.0
    seed: int = 0
    amp: bool = True
    device: str = "cuda"
    runs_dir: str = "runs"


def _autocast(cfg, dev):
    return torch.autocast("cuda", torch.bfloat16, enabled=cfg.amp and dev.type == "cuda")


class Rollouts:
    """All games of every player count, presented to the networks as one batch."""

    def __init__(self, cfg: Config, device):
        self.cfg, self.dev = cfg, device
        self.groups = [VecLudoN(n, p, device) for p, n in sorted(cfg.envs.items()) if n > 0]
        self.N = sum(g.n for g in self.groups)
        self.players = torch.cat([torch.full((g.n,), g.players, device=device) for g in self.groups])
        w = torch.tensor([cfg.seat_mix.get(k, 0.0) for k in KINDS], device=device)
        self.mix = w / w.sum()
        self.ar = torch.arange(self.N, device=device)
        self.seat_kind = torch.full((self.N, 4), SELF, dtype=torch.long, device=device)
        self._assign(torch.ones(self.N, dtype=torch.bool, device=device))
        self.last = torch.full((self.N, 4), -1, dtype=torch.long, device=device)
        self.phi_last = torch.zeros(self.N, 4, device=device)

    def _assign(self, mask):
        """Players for every seat of the games in ``mask``, at least one learner per table."""
        kind = torch.multinomial(self.mix, self.N * 4, replacement=True).view(self.N, 4)
        seats = torch.arange(4, device=self.dev).unsqueeze(0)
        real = seats < self.players.unsqueeze(1)
        none = ~((kind == SELF) & real).any(1)
        forced = torch.floor(torch.rand(self.N, device=self.dev) * self.players).long()
        kind = torch.where(none.unsqueeze(1) & (seats == forced.unsqueeze(1)), SELF, kind)
        self.seat_kind = torch.where(mask.unsqueeze(1), kind, self.seat_kind)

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
        self._assign(fin)


def collect(R: Rollouts, model, pool_net, has_pool, cfg: Config, buf, ref=None):
    T, dev, ar = cfg.rollout_len, R.dev, R.ar
    for k in ("rew", "done", "complete", "logp", "val"):
        buf[k].zero_()
    buf["act"].zero_()
    R.last.fill_(-1)
    for t in range(T):
        me, riv, pres, dice, mask, turn = R.view()
        has = mask.any(1)
        kind = R.seat_kind[ar, turn]
        a = torch.zeros(R.N, dtype=torch.long, device=dev)
        learner = has & (kind == SELF)
        li = learner.nonzero(as_tuple=True)[0]
        with torch.no_grad(), _autocast(cfg, dev):
            if li.numel():
                dist = Categorical(logits=model.logits(me[li], riv[li], pres[li], dice[li], mask[li]))
                al = dist.sample()
                a[li] = al
                buf["act"][t, li] = al
                buf["logp"][t, li] = dist.log_prob(al)
                buf["val"][t, li] = model.value(me[li], riv[li], pres[li], dice[li])
            pi = (has & (kind == POOL)).nonzero(as_tuple=True)[0]
            if pi.numel():
                net = pool_net if has_pool else model
                a[pi] = Categorical(logits=net.logits(me[pi], riv[pi], pres[pi], dice[pi], mask[pi])).sample()
            fi = (has & (kind == REF)).nonzero(as_tuple=True)[0]
            if fi.numel():
                a[fi] = Categorical(logits=(ref if ref is not None else model).logits(me[fi], riv[fi], pres[fi], dice[fi], mask[fi])).sample()
        hi = (has & (kind == HEUR)).nonzero(as_tuple=True)[0]
        if hi.numel():
            a[hi] = heuristic_multi(me[hi], riv[hi], mask[hi])
        ri = (has & (kind == RAND)).nonzero(as_tuple=True)[0]
        if ri.numel():
            a[ri] = torch.multinomial(mask[ri].float(), 1).squeeze(1)

        phi = potential_true4(me, riv) if model.kind == "full4" else potential_multi(me, riv, pres)
        prev = R.last[ar, turn]
        close = learner & (prev >= 0)
        pc = prev.clamp(min=0)
        buf["rew"].index_put_((pc, ar), torch.where(close, cfg.shaping * (cfg.gamma * phi - R.phi_last[ar, turn]), 0.0), accumulate=True)
        buf["complete"].index_put_((pc, ar), close.float(), accumulate=True)
        for k, v in (("me", me), ("riv", riv), ("pres", pres), ("dice", dice), ("mask", mask), ("valid", learner), ("seat", turn)):
            buf[k][t] = v
        R.last[ar, turn] = torch.where(learner, t, prev)
        R.phi_last[ar, turn] = torch.where(learner, phi, R.phi_last[ar, turn])

        R.tick(a, mask)

        fin, winner = R.finished()
        lose = -1.0 / (R.players.float() - 1)
        for s in range(4):
            end = fin & (R.last[:, s] >= 0)
            ls = R.last[:, s].clamp(min=0)
            out = torch.where(winner == s, 1.0, lose) - cfg.shaping * R.phi_last[:, s]
            buf["rew"].index_put_((ls, ar), torch.where(end, out, 0.0), accumulate=True)
            buf["done"].index_put_((ls, ar), end.float(), accumulate=True)
            buf["complete"].index_put_((ls, ar), end.float(), accumulate=True)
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


def ppo_update(model, opt, cfg: Config, buf, dev, N, ent_coef=None):
    ent_coef = cfg.entropy if ent_coef is None else ent_coef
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
            loss = pg + cfg.value_coef * vl - ent_coef * ent.mean()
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
    tmp = Path(str(path) + ".tmp")
    torch.save({"kind": model.kind, "model_args": {"hidden": model.hidden, "layers": model.layers},
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "meta": meta}, tmp)
    os.replace(tmp, path)


def load_model(path, dev, cfg: Config | None = None):
    if path == "scratch":
        return ARCHS[cfg.arch](cfg.hidden, cfg.layers).to(dev)
    ck = torch.load(path, map_location=dev, weights_only=False)
    if ck["kind"] in ARCHS:                            # continue a multiplayer model
        m = ARCHS[ck["kind"]](**ck["model_args"]).to(dev)
        m.load_state_dict(ck["state_dict"])
        return m
    base = AfterstateActorCritic(**ck["model_args"])   # start from a 2-player model
    base.load_state_dict(ck["state_dict"])
    return SeatedActorCritic.from_2p(base).to(dev)


def evaluate(model, ref, games, dev, players=(2, 3, 4)):
    """Win rates: vs heuristic bots ("h2".."h4") and at tables full of the reference ("r3", "r4")."""
    model.eval()
    ag = MultiAgent(model)
    res = {f"h{p}": play([ag] + ["heuristic"] * (p - 1), p, games, dev)[0][0] for p in players}
    if ref is not None:
        rg = MultiAgent(ref)
        for p in (q for q in players if q > 2):
            res[f"r{p}"] = play([ag] + [rg] * (p - 1), p, games, dev)[0][0]
    model.train()
    return res


def score(e):
    """Mean win rate relative to a fair share."""
    return sum(v * int(k[1]) for k, v in e.items()) / len(e)


def fmt(e):
    return " | ".join(f"{k} {100 * v:.1f}%" for k, v in e.items())


def train(cfg: Config):
    dev = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed); random.seed(cfg.seed)
    run = Path(cfg.runs_dir) / cfg.name
    run.mkdir(parents=True, exist_ok=True)
    model = load_model(cfg.init_from, dev, cfg)
    ref = load_model(cfg.reference, dev).eval() if cfg.reference else None
    pool_net = type(model)(model.hidden, model.layers).to(dev).eval()
    players = tuple(p for p, n in sorted(cfg.envs.items()) if n > 0)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)
    state = {"update": 0, "samples": 0, "elapsed": 0.0, "best": -1.0, "best_at": 0.0, "hist": [], "pool": []}
    if (run / "resume.pt").exists():
        ck = torch.load(run / "resume.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); state = ck["state"]
        print(f"resumed {cfg.name} at update {state['update']}, {state['elapsed']:.1f} min", flush=True)
    else:
        (run / "config.json").write_text(json.dumps(asdict(cfg), indent=1, default=str))
    pool = state["pool"]
    has_pool = False
    if pool:
        pool_net.load_state_dict(random.choice(pool)); has_pool = True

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

    t0 = time.time() - state["elapsed"] * 60
    minutes = lambda: (time.time() - t0) / 60  # noqa: E731

    def checkpoint():
        state["elapsed"] = minutes()
        state["pool"] = pool
        save_resume(run, model, opt, state)

    def check():
        e = evaluate(model, ref, cfg.eval_games, dev, players)
        rec = {"update": state["update"], "minutes": round(minutes(), 2), "samples": state["samples"], "eval": e, "score": score(e)}
        state["hist"].append(rec)
        (run / "history.json").write_text(json.dumps(state["hist"], indent=1))
        tag = ""
        if score(e) > state["best"]:
            state["best"], state["best_at"] = score(e), minutes()
            save(run / "best.pt", model, rec)
            tag = "  (best)"
        print(f"{minutes():6.1f} min  {state['samples'] / 1e6:6.0f}M decisions  {fmt(e)}  score {score(e):.3f}{tag}", flush=True)

    if not state["hist"]:
        check()
    last_eval = last_resume = minutes()
    stop = ""
    while True:
        m = minutes()
        if m >= cfg.minutes:
            stop = "budget"
            break
        if m >= cfg.min_minutes and m - state["best_at"] >= cfg.patience_minutes:
            stop = f"no improvement for {cfg.patience_minutes:.0f} min"
            break
        frac = m / cfg.minutes
        start = 1 - cfg.decay_frac
        lr = cfg.lr if frac < start else cfg.lr * (1 - (1 - cfg.lr_final_frac) * (frac - start) / cfg.decay_frac)
        for g in opt.param_groups:
            g["lr"] = lr
        ent = cfg.entropy if cfg.entropy_final is None else cfg.entropy + (cfg.entropy_final - cfg.entropy) * min(frac, 1.0)
        model.eval()
        collect(R, model, pool_net, has_pool, cfg, buf, ref)
        model.train()
        st = ppo_update(model, opt, cfg, buf, dev, N, ent)
        state["update"] += 1
        state["samples"] += st["samples"]
        u = state["update"]
        if u % cfg.pool_every == 0:
            pool.append({k: v.detach().clone() for k, v in model.state_dict().items()})
            del pool[:-cfg.pool_size]
        if pool and u % cfg.pool_refresh == 0:
            pool_net.load_state_dict(random.choice(pool)); has_pool = True
        if minutes() - last_eval >= cfg.eval_minutes:
            check()
            last_eval = minutes()
        if minutes() - last_resume >= cfg.resume_minutes:
            checkpoint()
            last_resume = minutes()
    check()
    checkpoint()
    save(run / "last.pt", model, {"update": state["update"], "samples": state["samples"]})
    (run / "DONE").write_text(stop + "\n")
    print(f"done ({stop}): {state['update']} updates, {state['samples'] / 1e6:.0f}M decisions in {minutes():.1f} min; "
          f"best score {state['best']:.3f} at {state['best_at']:.0f} min -> {run / 'best.pt'}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--name", default="multi_ft")
    ap.add_argument("--init-from", default="models/ppo_final.pt", help="2-player model, or a seated checkpoint to continue")
    ap.add_argument("--reference", help="seated or 2-player model to measure progress against at 3-4 player tables")
    ap.add_argument("--envs", type=int, nargs=3, metavar=("N2", "N3", "N4"))
    ap.add_argument("--eval-games", type=int, default=8192)
    ap.add_argument("--eval-minutes", type=float, default=3.5)
    ap.add_argument("--min-minutes", type=float, default=60.0)
    ap.add_argument("--patience", type=float, default=40.0, help="minutes without a new best before stopping")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--decay-frac", type=float, default=0.3, help="share of the budget over which the learning rate falls (1 = from the start)")
    ap.add_argument("--epochs", type=int, default=4, help="passes over each batch of games")
    ap.add_argument("--arch", choices=sorted(ARCHS), default="seated", help="network for --init-from scratch")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--entropy", type=float, default=0.002)
    ap.add_argument("--entropy-final", type=float, help="entropy weight at the end of the budget (linear)")
    ap.add_argument("--seat-mix", help="e.g. self=0.5,pool=0.2,reference=0.15,heuristic=0.1,random=0.05")
    ap.add_argument("overrides", nargs="*", help="name=<run> (as passed by scripts/supervise.sh)")
    a = ap.parse_args(argv)
    name = a.name
    for o in a.overrides:
        k, _, v = o.partition("=")
        if k != "name":
            raise SystemExit(f"unknown override {o!r}")
        name = v
    cfg = Config(minutes=a.minutes, name=name, eval_games=a.eval_games, init_from=a.init_from, reference=a.reference,
                 eval_minutes=a.eval_minutes, min_minutes=a.min_minutes, patience_minutes=a.patience, lr=a.lr,
                 epochs=a.epochs, arch=a.arch, hidden=a.hidden, layers=a.layers, entropy=a.entropy,
                 entropy_final=a.entropy_final, decay_frac=a.decay_frac)
    if a.seat_mix:
        cfg.seat_mix = {k: float(v) for k, v in (kv.split("=") for kv in a.seat_mix.split(","))}
        if set(cfg.seat_mix) - set(KINDS):
            raise SystemExit(f"--seat-mix: kinds are {KINDS}")
    if a.envs:
        cfg.envs = {2: a.envs[0], 3: a.envs[1], 4: a.envs[2]}
    train(cfg)


if __name__ == "__main__":
    main()
