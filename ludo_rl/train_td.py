"""TD(lambda) afterstate value learning with self-play (TD-Gammon style), on the GPU engine.

    python -m ludo_rl.train_td --config configs/td_gpu.yaml [--set key=value ...]

The network learns V(afterstate) = expected outcome (+1 win / -1 loss) for the
player who just moved, from the position right after the move. Play is greedy
in V over all legal (die, piece) moves (epsilon-random exploration while
training). Every move of both players is a training sample.

Targets are lambda-returns along each game's afterstate sequence. Consecutive
afterstates can belong to the same player (bonus roll / remaining dice) or the
other player, so the next value is sign-flipped when the mover changes:

    G_t = +1                                         if move t won the game
    G_t = s_t * ((1 - lambda) * V(a_t+1) + lambda * G_t+1)   otherwise,
    s_t = +1 if the same player made move t+1, else -1
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from tqdm import tqdm

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from ludo_rl.afterstate import ENC_DIM, _mlp, apply_moves, encode  # noqa: E402
from ludo_rl.gpu_env import VecLudo  # noqa: E402
from ludo_rl.resume import load_resume, save_resume  # noqa: E402
from ludo_rl.train_gpu import _autocast, evaluate_gpu  # noqa: E402


class AfterstateValue(nn.Module):
    kind = "afterstate_value"

    def __init__(self, hidden: int = 256, layers: int = 2):
        super().__init__()
        self.hidden, self.layers = hidden, layers
        self.net = _mlp(ENC_DIM, hidden, 1, layers, 1.0)

    def forward(self, me, opp, dice, bonus):
        return torch.tanh(self.net(encode(me, opp, dice, bonus)).squeeze(-1).float())

    def move_values(self, me, opp, dice, mask):
        """[B,24] value of each legal move for the mover (-inf for illegal); winning moves = 1."""
        b, c = mask.nonzero(as_tuple=True)
        me2, opp2, d2, bonus = apply_moves(me[b], opp[b], dice[b], c)
        v = self.forward(me2, opp2, d2, bonus)
        v = torch.where((me2 == 56).all(1), torch.ones_like(v), v)
        out = torch.full(mask.shape, -float("inf"), device=mask.device)
        out[b, c] = v
        return out

    def act(self, me, opp, dice, mask, greedy: bool = True):
        """Interface shared with AfterstateActorCritic (used by evaluate_gpu)."""
        vals = self.move_values(me, opp, dice, mask)
        vals = vals + 1e-4 * torch.rand_like(vals)       # random tie-break
        return vals.argmax(1), None


@dataclass
class Config:
    name: str = "td_gpu"
    hidden: int = 256
    layers: int = 2
    total_steps: int = 1_000_000_000    # env ticks
    num_envs: int = 16384
    rollout_len: int = 32
    lr: float = 5e-4
    lr_final_frac: float = 0.1
    td_lambda: float = 0.8
    epochs: int = 2
    minibatch_size: int = 32768
    max_grad_norm: float = 1.0
    eps_start: float = 0.05
    eps_end: float = 0.005
    eval_every: int = 25
    eval_games: int = 16384
    seed: int = 0
    amp: bool = True
    device: str = "cuda"
    gpu_mem_fraction: float | None = None
    runs_dir: str = "runs"
    init_from: str | None = None
    resume: bool = True
    resume_every: int = 20

    @classmethod
    def from_yaml(cls, path, overrides):
        data = yaml.safe_load(Path(path).read_text()) if path else {}
        for item in overrides:
            k, v = item.split("=", 1)
            data[k] = yaml.safe_load(v)
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**data)


def save(path, model: AfterstateValue, meta: dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "format": "ludo_rl/1", "kind": "afterstate_value",
        "model_args": {"hidden": model.hidden, "layers": model.layers},
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "meta": meta,
    }, path)


def load_value_model(path, device="cpu") -> AfterstateValue:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = AfterstateValue(**ckpt["model_args"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()


def collect(env: VecLudo, model, cfg: Config, eps: float, buf: dict):
    """Self-play for T ticks; stores the chosen afterstate of every move."""
    dev = env.device
    T = cfg.rollout_len
    games = wins0 = torch.zeros((), device=dev)
    for t in range(T):
        me, opp, dice = env.mover_view()
        mask = env.legal()
        has = mask.any(1)
        with torch.no_grad(), _autocast(cfg.amp, dev):
            vals = model.move_values(me, opp, dice, mask | ~has.unsqueeze(1))
        greedy = (vals + 1e-4 * torch.rand_like(vals)).argmax(1)
        rand = torch.multinomial(mask.float() + 1e-9, 1).squeeze(1)
        a = torch.where(torch.rand(env.n, device=dev) < eps, rand, greedy)
        me2, opp2, d2, bonus = apply_moves(me, opp, dice, a)
        buf["me"][t], buf["opp"][t], buf["dice"][t], buf["bonus"][t] = me2, opp2, d2, bonus
        buf["val"][t] = vals.gather(1, a.unsqueeze(1)).squeeze(1).clamp(-1, 1)
        buf["mover"][t] = env.turn
        buf["valid"][t] = has
        env.tick(a, mask)
        buf["term"][t] = env.done & has
        games = games + env.done.sum()
        env.reset(env.done, settle=False)
    return games


def td_targets(buf: dict, lam: float):
    T = buf["val"].shape[0]
    N = buf["val"].shape[1]
    dev = buf["val"].device
    G = torch.zeros(T, N, device=dev)
    train = torch.zeros(T, N, dtype=torch.bool, device=dev)
    g_next = torch.zeros(N, device=dev)
    v_next = torch.zeros(N, device=dev)
    mover_next = torch.full((N,), -1, dtype=torch.long, device=dev)
    have_next = torch.zeros(N, dtype=torch.bool, device=dev)
    for t in reversed(range(T)):
        ok, term = buf["valid"][t], buf["term"][t]
        sign = torch.where(buf["mover"][t] == mover_next, 1.0, -1.0)
        g = torch.where(term, torch.ones_like(g_next), sign * ((1 - lam) * v_next + lam * g_next))
        complete = term | have_next
        train[t] = ok & complete & ~term          # terminal afterstates are known to be +1
        g = torch.where(ok & ~complete, buf["val"][t], g)  # truncated: bootstrap from own value
        G[t] = g
        g_next = torch.where(ok, g, g_next)
        v_next = torch.where(ok, torch.where(term, torch.ones_like(g), buf["val"][t]), v_next)
        mover_next = torch.where(ok, buf["mover"][t], mover_next)
        have_next = have_next | ok
    return G, train


def update(model, opt, cfg: Config, buf: dict, G, train_mask, device):
    idx = train_mask.flatten().nonzero().squeeze(1)
    data = {k: buf[k].flatten(0, 1)[idx] for k in ("me", "opp", "dice", "bonus")}
    target = G.flatten()[idx]
    n = idx.numel()
    loss_sum, steps = 0.0, 0
    for _ in range(cfg.epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, cfg.minibatch_size):
            j = perm[i:i + cfg.minibatch_size]
            with _autocast(cfg.amp, device):
                v = model(data["me"][j], data["opp"][j], data["dice"][j], data["bonus"][j])
            loss = (v - target[j]).pow(2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            opt.step()
            loss_sum += loss.detach()
            steps += 1
    var = target.var()
    with torch.no_grad():
        old = buf["val"].flatten()[idx]
        ev = 1 - (target - old).var() / (var + 1e-8)
    return {"loss": float(loss_sum) / max(steps, 1), "samples": n, "grad_steps": steps,
            "explained_var": float(ev), "target_mean": float(target.mean())}


def train(cfg: Config) -> Path:
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = torch.device(cfg.device if (cfg.device == "cpu" or torch.cuda.is_available()) else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        if cfg.gpu_mem_fraction:
            torch.cuda.set_per_process_memory_fraction(cfg.gpu_mem_fraction)
    run = Path(cfg.runs_dir) / cfg.name
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.yaml").write_text(yaml.safe_dump(asdict(cfg), sort_keys=False))

    model = AfterstateValue(cfg.hidden, cfg.layers).to(device)
    if cfg.init_from:
        model.load_state_dict(load_value_model(cfg.init_from, device).state_dict())
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)
    env = VecLudo(cfg.num_envs, device)
    env.reset(settle=False)
    T, N = cfg.rollout_len, cfg.num_envs
    z = lambda *s, dt=torch.float: torch.zeros(T, N, *s, dtype=dt, device=device)  # noqa: E731
    buf = {"me": z(4, dt=torch.long), "opp": z(4, dt=torch.long), "dice": z(6, dt=torch.long),
           "bonus": z(dt=torch.bool), "val": z(), "mover": z(dt=torch.long), "valid": z(dt=torch.bool),
           "term": z(dt=torch.bool)}

    updates = max(1, cfg.total_steps // (T * N))
    best, samples, start, time_offset = -1.0, 0, 1, 0.0
    state = load_resume(run, model, opt, device) if cfg.resume else None
    if state:
        start, samples = state["update"] + 1, state["learner_steps"]
        best, time_offset = state["best"], state.get("time", 0.0)
        print(f"resuming {run} at update {start} ({samples / 1e6:.0f}M samples, best {best:.3f})")
    log = (run / "metrics.jsonl").open("a")
    pbar = tqdm(total=updates * T * N, initial=(start - 1) * T * N, unit="tick", unit_scale=True, dynamic_ncols=True)
    t0 = time.time() - time_offset
    for u in range(start, updates + 1):
        frac = (u - 1) / max(updates - 1, 1)
        for g in opt.param_groups:
            g["lr"] = cfg.lr * (1 - frac * (1 - cfg.lr_final_frac))
        eps = cfg.eps_start + frac * (cfg.eps_end - cfg.eps_start)
        model.eval()
        games = collect(env, model, cfg, eps, buf)
        G, mask = td_targets(buf, cfg.td_lambda)
        model.train()
        stats = update(model, opt, cfg, buf, G, mask, device)
        model.eval()
        samples += stats["samples"]
        el = time.time() - t0
        rec = {"tick": u * T * N, "learner_steps": samples, "update": u, "time": round(el, 1),
               "learner_sps": round(samples / el), "games": float(games), "eps": eps,
               "lr": opt.param_groups[0]["lr"], **stats}
        if device.type == "cuda":
            rec["gpu_mem_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        if u % cfg.eval_every == 0 or u == updates:
            rec["eval/heuristic"] = evaluate_gpu(model, "heuristic", cfg.eval_games, device, amp=cfg.amp)
            rec["eval/random"] = evaluate_gpu(model, "random", cfg.eval_games // 4, device, amp=cfg.amp)
            pbar.write(f"[{samples / 1e6:7.1f}M samples] vs heuristic {100 * rec['eval/heuristic']:.1f}% | "
                       f"vs random {100 * rec['eval/random']:.1f}% | expl.var {stats['explained_var']:.2f} | "
                       f"loss {stats['loss']:.4f} | {rec['learner_sps']:,} samples/s")
            meta = {"learner_steps": samples, "config": cfg.name, "eval_heuristic_gpu": rec["eval/heuristic"]}
            if rec["eval/heuristic"] > best:
                best = rec["eval/heuristic"]
                save(run / "best.pt", model, meta)
            save(run / f"step_{samples // 1_000_000:05d}M.pt", model, meta)
        save(run / "latest.pt", model, {"learner_steps": samples, "config": cfg.name})
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if u % cfg.resume_every == 0:
            save_resume(run, model, opt, {"update": u, "learner_steps": samples, "best": best, "time": el})
        pbar.update(T * N)
    pbar.close()
    log.close()
    (run / "DONE").write_text(f"finished at update {updates}, {samples} samples\n")
    return run


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = p.parse_args(argv)
    print(f"run dir: {train(Config.from_yaml(args.config, args.set))}")


if __name__ == "__main__":
    main()
