"""PPO on the batched GPU engine with an afterstate policy.

    python -m ludo_rl.train_gpu --config configs/ppo_gpu.yaml [--set key=value ...]

Fixes relative to the notebook-era trainer (see docs/IMPROVEMENTS.md):
  * thousands of games in parallel on the GPU instead of 64 in a Python loop
  * the agent chooses the die *and* the piece, sees every pending die and the
    opponent's whole board (afterstate policy, ludo_rl.afterstate)
  * reward = +1 win / -1 loss, plus potential-based race shaping (cannot change
    the optimal policy) instead of hand-tuned bonuses
  * minibatch PPO (many gradient steps per rollout), KL early stop, LR annealing
  * league: current self, a pool of past selves, heuristic, random; random seats
  * evaluation on thousands of GPU games, so model selection is not noise

Rollouts advance every game by exactly one move per tick (learner or opponent,
whoever is to move). A learner transition runs from one of its decisions to its
next decision in the same env; its reward is written back when that happens.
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
import yaml
from torch.distributions import Categorical

# Tensor shapes change every tick (number of legal moves), which fragments the
# default CUDA caching allocator; expandable segments avoid that. Must be set
# before the first CUDA allocation.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from tqdm import tqdm

from ludo_rl.afterstate import AfterstateActorCritic, potential
from ludo_rl.game import SAFE_SQUARES
from ludo_rl.gpu_env import VecLudo
from ludo_rl.resume import load_resume, save_resume

SELF, POOL, HEUR, RAND = 0, 1, 2, 3
KINDS = {"self": SELF, "pool": POOL, "heuristic": HEUR, "random": RAND}


@dataclass
class Config:
    name: str = "ppo_gpu"
    hidden: int = 256
    layers: int = 2

    total_steps: int = 500_000_000      # env ticks summed over envs (~half are learner moves)
    num_envs: int = 16384
    rollout_len: int = 64               # ticks per env per update
    lr: float = 3e-4
    lr_final_frac: float = 0.1
    gamma: float = 0.999
    gae_lambda: float = 0.95
    clip: float = 0.2
    epochs: int = 4
    minibatch_size: int = 32768
    value_coef: float = 0.5
    max_grad_norm: float = 1.0
    target_kl: float = 0.03
    entropy_start: float = 0.01
    entropy_end: float = 0.001
    shaping: float = 0.5                # weight of the race-lead potential
    random_seat: bool = True

    opponents: dict = field(default_factory=lambda: {"self": 0.5, "pool": 0.3, "heuristic": 0.15, "random": 0.05})
    pool_every: int = 10                # updates between snapshots added to the pool
    pool_size: int = 64
    pool_refresh: int = 5               # updates between re-sampling the pool opponent

    eval_every: int = 25                # updates
    eval_games: int = 16384
    seed: int = 0
    amp: bool = True                    # bf16 autocast on CUDA
    gpu_mem_fraction: float | None = None  # cap this process's GPU memory (fail loudly instead of
                                           # spilling into shared system memory under WSL/Windows)
    device: str = "cuda"
    runs_dir: str = "runs"
    init_from: str | None = None
    resume: bool = True                 # continue runs/<name> if it was interrupted
    resume_every: int = 20              # updates between resume.pt saves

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


def _autocast(cfg_amp: bool, device: torch.device):
    return torch.autocast("cuda", torch.bfloat16, enabled=cfg_amp and device.type == "cuda")


# ------------------------------------------------------------------ opponents
def heuristic_actions(me, opp, mask, safe):
    """GPU port of policies.HeuristicPolicy (scores each move with its own die value)."""
    v = torch.arange(1, 7, device=me.device).repeat_interleave(4)
    p = torch.arange(4, device=me.device).repeat(6)
    cur = me[:, p]
    target = cur + v
    opp_loc = torch.where(opp <= 24, opp + 26, opp - 26)
    opp_loc = torch.where((opp >= 0) & (opp <= 50), opp_loc, torch.full_like(opp, -100))
    tsafe = safe[target.clamp(0, 56)]
    csafe = safe[cur.clamp(0, 56)] & (cur >= 0)
    hit = (opp_loc.unsqueeze(1) == target.unsqueeze(2)).any(2)
    gap = target.unsqueeze(2) - opp_loc.unsqueeze(1)
    danger = ((gap > 0) & (gap <= 6)).any(2)
    on = (cur >= 0).float()
    score = 60.0 * (cur == -1).float() + on * (
        200.0 * (target == 56).float() + 150.0 * (hit & ~tsafe).float() + 50.0 * (tsafe & ~csafe).float()
        + 0.5 * target.float() - 30.0 * (csafe & ~tsafe).float() - 20.0 * danger.float()
    )
    score = score + 2.0 * torch.rand_like(score)
    return score.masked_fill(~mask, -1e9).argmax(1)


def random_actions(mask):
    return torch.multinomial(mask.float() + 1e-9, 1).squeeze(1)


def _safe_mask(mask):
    """Rows with no legal move get an all-true mask so the softmax stays finite."""
    return mask | ~mask.any(1, keepdim=True)


class League:
    """Opponent assignment is static per env slot (contiguous slices), so every
    opponent type runs as one dense batch with no synchronisation."""

    def __init__(self, cfg: Config, model: AfterstateActorCritic, n: int, device):
        self.cfg, self.model, self.device = cfg, model, device
        self.pool: list[dict] = []
        self.pool_net = AfterstateActorCritic(cfg.hidden, cfg.layers).to(device).eval()
        self.has_pool = False
        w = {k: cfg.opponents.get(k, 0.0) for k in KINDS}
        total = sum(w.values())
        counts, start = {}, 0
        for k in ("self", "pool", "heuristic", "random"):
            c = int(round(n * w[k] / total)) if k != "random" else n - start
            counts[k] = (start, start + c)
            start += c
        self.slices = {KINDS[k]: slice(*v) for k, v in counts.items() if v[1] > v[0]}
        self.kind = torch.empty(n, dtype=torch.long, device=device)
        for k, s in self.slices.items():
            self.kind[s] = k
        self.safe = torch.zeros(57, dtype=torch.bool, device=device)
        self.safe[list(SAFE_SQUARES)] = True

    def snapshot(self):
        self.pool.append({k: v.detach().clone() for k, v in self.model.state_dict().items()})
        if len(self.pool) > self.cfg.pool_size:
            self.pool.pop(0)

    def refresh(self):
        if self.pool:
            self.pool_net.load_state_dict(random.choice(self.pool))
            self.has_pool = True

    @torch.no_grad()
    def opponent_actions(self, a_self, me, opp, dice, mask):
        """Actions for every env as if the opponent were to move; ``a_self`` is the learner's sample."""
        a = a_self.clone()
        for k, s in self.slices.items():
            if k == POOL and self.has_pool:
                with _autocast(self.cfg.amp, self.device):
                    a[s] = self.pool_net.act(me[s], opp[s], dice[s], _safe_mask(mask[s]))[0]
            elif k == HEUR:
                a[s] = heuristic_actions(me[s], opp[s], mask[s], self.safe)
            elif k == RAND:
                a[s] = random_actions(mask[s])
        return a


# ------------------------------------------------------------------ rollouts
class Runner:
    def __init__(self, cfg: Config, league: League, device):
        self.cfg, self.league, self.device = cfg, league, device
        n = cfg.num_envs
        self.env = VecLudo(n, device)
        self.env.reset(settle=False)
        self.seat = self._seats(n)
        self.games = torch.zeros((), device=device)
        self.wins = torch.zeros((), device=device)
        self.wins_by_kind = torch.zeros(4, device=device)
        self.games_by_kind = torch.zeros(4, device=device)

    def _seats(self, n):
        if self.cfg.random_seat:
            return torch.randint(0, 2, (n,), device=self.device)
        return torch.zeros(n, dtype=torch.long, device=self.device)


def collect(runner: Runner, model, cfg: Config, buf: dict):
    env, league, dev = runner.env, runner.league, runner.device
    T, N = cfg.rollout_len, cfg.num_envs
    ar = env.ar
    last = torch.full((N,), -1, dtype=torch.long, device=dev)   # tick of this env's pending learner transition
    phi_last = torch.zeros(N, device=dev)
    for k in ("rew", "done"):
        buf[k].zero_()
    buf["complete"].zero_()

    for t in range(T):
        me, opp, dice = env.mover_view()
        mask = env.legal()
        has = mask.any(1)
        learner = has & (env.turn == runner.seat)
        with torch.no_grad(), _autocast(cfg.amp, dev):
            logits = model.logits(me, opp, dice, _safe_mask(mask))
            val = model.value(me, opp, dice)
        dist = Categorical(logits=logits)
        a_l = dist.sample()
        a = torch.where(learner, a_l, league.opponent_actions(a_l, me, opp, dice, mask))

        # close the previous learner transition of envs where the learner decides now
        phi = potential(me, opp)
        close = learner & (last >= 0)
        li = last.clamp(min=0)
        buf["rew"].index_put_((li, ar), torch.where(close, cfg.shaping * (cfg.gamma * phi - phi_last), 0.0), accumulate=True)
        buf["complete"].index_put_((li, ar), close.float(), accumulate=True)

        buf["me"][t], buf["opp"][t], buf["dice"][t], buf["mask"][t] = me, opp, dice, mask
        buf["act"][t], buf["logp"][t], buf["val"][t], buf["valid"][t] = a_l, dist.log_prob(a_l), val, learner
        last = torch.where(learner, t, last)
        phi_last = torch.where(learner, phi, phi_last)

        env.tick(a, mask)

        fin = env.done
        won = env.winner == runner.seat
        end = fin & (last >= 0)
        li = last.clamp(min=0)
        outcome = torch.where(won, 1.0, -1.0) - cfg.shaping * phi_last
        buf["rew"].index_put_((li, ar), torch.where(end, outcome, 0.0), accumulate=True)
        buf["done"].index_put_((li, ar), end.float(), accumulate=True)
        buf["complete"].index_put_((li, ar), end.float(), accumulate=True)
        runner.games += fin.sum()
        runner.wins += (fin & won).sum()
        runner.games_by_kind.index_add_(0, league.kind, fin.float())
        runner.wins_by_kind.index_add_(0, league.kind, (fin & won).float())
        last = torch.where(fin, -1, last)
        runner.seat = torch.where(fin, runner._seats(N), runner.seat)
        env.reset(fin, settle=False)


def ppo_update(model, opt, cfg: Config, buf: dict, ent_coef: float, device):
    T = cfg.rollout_len
    valid, complete = buf["valid"], buf["complete"] > 0
    ok_all = valid & complete
    adv = torch.zeros_like(buf["rew"])
    next_v = torch.zeros_like(buf["val"][0])
    gae = torch.zeros_like(next_v)
    for t in reversed(range(T)):
        v = buf["val"][t]
        ok = ok_all[t]
        nd = 1.0 - buf["done"][t]
        delta = buf["rew"][t] + cfg.gamma * next_v * nd - v
        g = delta + cfg.gamma * cfg.gae_lambda * nd * gae
        adv[t] = torch.where(ok, g, 0.0)
        gae = torch.where(ok, g, torch.where(valid[t], 0.0, gae))   # truncated transition: bootstrap from its value
        next_v = torch.where(valid[t], v, next_v)
    ret = adv + buf["val"]

    idx = ok_all.flatten().nonzero().squeeze(1)
    keys = ("me", "opp", "dice", "mask", "act", "logp", "val")
    data = {k: buf[k].flatten(0, 1)[idx] for k in keys}
    data["adv"], data["ret"] = adv.flatten()[idx], ret.flatten()[idx]
    n = idx.numel()

    stats = {"pg_loss": 0.0, "v_loss": 0.0, "entropy": 0.0, "kl": 0.0, "clip_frac": 0.0}
    steps = 0
    for _ in range(cfg.epochs):
        perm = torch.randperm(n, device=device)
        kls = []
        for i in range(0, n, cfg.minibatch_size):
            j = perm[i:i + cfg.minibatch_size]
            with _autocast(cfg.amp, device):
                logp, ent, v = model.evaluate(data["me"][j], data["opp"][j], data["dice"][j], data["mask"][j], data["act"][j])
            a = data["adv"][j]
            a = (a - a.mean()) / (a.std() + 1e-8)
            logratio = logp - data["logp"][j]
            ratio = logratio.exp()
            pg = -torch.min(ratio * a, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a).mean()
            vl = 0.5 * (v - data["ret"][j]).pow(2).mean()
            loss = pg + cfg.value_coef * vl - ent_coef * ent.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            opt.step()
            with torch.no_grad():
                kl = ((ratio - 1) - logratio).mean()
                kls.append(kl)
                stats["pg_loss"] += pg.detach()
                stats["v_loss"] += vl.detach()
                stats["entropy"] += ent.mean().detach()
                stats["kl"] += kl
                stats["clip_frac"] += ((ratio - 1).abs() > cfg.clip).float().mean()
            steps += 1
        if cfg.target_kl and torch.stack(kls).mean().item() > cfg.target_kl:
            break
    out = {k: float(v) / max(steps, 1) for k, v in stats.items()}
    out["grad_steps"] = steps
    out["samples"] = n
    r = data["ret"]
    out["explained_var"] = float(1 - (r - data["val"]).var() / (r.var() + 1e-8))
    return out


# ------------------------------------------------------------------ evaluation
@torch.no_grad()
def evaluate_gpu(model, opponent: str, games: int, device, greedy: bool = True, amp: bool = True,
                 opponent_model: AfterstateActorCritic | None = None) -> float:
    """Each of ``games`` envs plays one game (seats alternate); returns the model's win rate."""
    env = VecLudo(games, device)
    env.reset(settle=False)
    seat = torch.arange(games, device=device) % 2
    safe = torch.zeros(57, dtype=torch.bool, device=device)
    safe[list(SAFE_SQUARES)] = True
    for i in range(100_000):
        if i % 32 == 0 and bool(env.done.all()):
            break
        me, opp, dice = env.mover_view()
        mask = env.legal()
        sm = _safe_mask(mask)
        with torch.autocast("cuda", torch.bfloat16, enabled=amp and device.type == "cuda"):
            a = model.act(me, opp, dice, sm, greedy=greedy)[0]
            if opponent == "model":
                b = opponent_model.act(me, opp, dice, sm, greedy=greedy)[0]
        if opponent == "heuristic":
            b = heuristic_actions(me, opp, mask, safe)
        elif opponent == "random":
            b = random_actions(mask)
        env.tick(torch.where(env.turn == seat, a, b), mask)
    return (env.winner == seat).float().mean().item()


def save(path, model: AfterstateActorCritic, meta: dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "format": "ludo_rl/1", "kind": "afterstate",
        "model_args": {"hidden": model.hidden, "layers": model.layers},
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "meta": meta,
    }, path)


def make_buffers(T, N, device):
    z = lambda *s, dt=torch.float: torch.zeros(T, N, *s, dtype=dt, device=device)  # noqa: E731
    return {
        "me": z(4, dt=torch.long), "opp": z(4, dt=torch.long), "dice": z(6, dt=torch.long),
        "mask": z(24, dt=torch.bool), "act": z(dt=torch.long), "logp": z(), "val": z(),
        "rew": z(), "done": z(), "valid": z(dt=torch.bool), "complete": z(),
    }


# ------------------------------------------------------------------ main loop
def train(cfg: Config) -> Path:
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = torch.device(cfg.device if (cfg.device == "cpu" or torch.cuda.is_available()) else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if cfg.gpu_mem_fraction:
            torch.cuda.set_per_process_memory_fraction(cfg.gpu_mem_fraction)
    run = Path(cfg.runs_dir) / cfg.name
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.yaml").write_text(yaml.safe_dump(asdict(cfg), sort_keys=False))

    model = AfterstateActorCritic(cfg.hidden, cfg.layers).to(device)
    if cfg.init_from:
        model.load_state_dict(torch.load(cfg.init_from, map_location=device, weights_only=False)["state_dict"])
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)
    league = League(cfg, model, cfg.num_envs, device)
    runner = Runner(cfg, league, device)
    T, N = cfg.rollout_len, cfg.num_envs
    buf = make_buffers(T, N, device)

    updates = max(1, cfg.total_steps // (T * N))
    best, learner_steps, start, time_offset = -1.0, 0, 1, 0.0
    state = load_resume(run, model, opt, device) if cfg.resume else None
    if state:
        start, learner_steps = state["update"] + 1, state["learner_steps"]
        best, time_offset = state["best"], state.get("time", 0.0)
        league.pool = state.get("pool", [])
        league.refresh()
        print(f"resuming {run} at update {start} ({learner_steps / 1e6:.0f}M learner steps, best {best:.3f})")
    log = (run / "metrics.jsonl").open("a")
    pbar = tqdm(total=updates * T * N, initial=(start - 1) * T * N, unit="tick", unit_scale=True, dynamic_ncols=True)
    t0 = time.time() - time_offset
    for u in range(start, updates + 1):
        frac = (u - 1) / max(updates - 1, 1)
        for g in opt.param_groups:
            g["lr"] = cfg.lr * (1 - frac * (1 - cfg.lr_final_frac))
        ent = cfg.entropy_start + frac * (cfg.entropy_end - cfg.entropy_start)

        g0, w0 = runner.games.item(), runner.wins.item()
        gk0, wk0 = runner.games_by_kind.clone(), runner.wins_by_kind.clone()
        model.eval()
        collect(runner, model, cfg, buf)
        model.train()
        stats = ppo_update(model, opt, cfg, buf, ent, device)
        model.eval()
        learner_steps += stats["samples"]

        if u % cfg.pool_every == 0:
            league.snapshot()
        if u % cfg.pool_refresh == 0:
            league.refresh()

        ticks = u * T * N
        games = runner.games.item() - g0
        el = time.time() - t0
        rec = {"tick": ticks, "learner_steps": learner_steps, "update": u, "time": round(el, 1),
               "learner_sps": round(learner_steps / el), "train_win_rate": (runner.wins.item() - w0) / games if games else None,
               "games": games, "lr": opt.param_groups[0]["lr"], "ent_coef": ent, **stats}
        if device.type == "cuda":
            rec["gpu_mem_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
            rec["gpu_mem_reserved_gb"] = round(torch.cuda.memory_reserved() / 2**30, 2)
        gk, wk = runner.games_by_kind - gk0, runner.wins_by_kind - wk0
        for name, k in KINDS.items():
            if gk[k] > 0:
                rec[f"train_wr/{name}"] = float(wk[k] / gk[k])
        if u % cfg.eval_every == 0 or u == updates:
            rec["eval/heuristic"] = evaluate_gpu(model, "heuristic", cfg.eval_games, device, amp=cfg.amp)
            rec["eval/random"] = evaluate_gpu(model, "random", cfg.eval_games // 4, device, amp=cfg.amp)
            pbar.write(f"[{learner_steps / 1e6:7.1f}M learner steps] vs heuristic {100 * rec['eval/heuristic']:.1f}% | "
                       f"vs random {100 * rec['eval/random']:.1f}% | expl.var {stats['explained_var']:.2f} | "
                       f"kl {stats['kl']:.4f} | {rec['learner_sps']:,} learner steps/s")
            meta = {"learner_steps": learner_steps, "config": cfg.name, "shaping": cfg.shaping, "eval_heuristic_gpu": rec["eval/heuristic"]}
            if rec["eval/heuristic"] > best:
                best = rec["eval/heuristic"]
                save(run / "best.pt", model, meta)
            save(run / f"step_{learner_steps // 1_000_000:05d}M.pt", model, meta)
        save(run / "latest.pt", model, {"learner_steps": learner_steps, "config": cfg.name, "shaping": cfg.shaping})
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if u % cfg.resume_every == 0:
            save_resume(run, model, opt, {"update": u, "learner_steps": learner_steps, "best": best,
                                          "time": el, "pool": league.pool})
        pbar.update(T * N)
        twr = rec["train_win_rate"]
        pbar.set_description(f"train win {100 * twr:.1f}%" if twr is not None else "")
    pbar.close()
    log.close()
    (run / "DONE").write_text(f"finished at update {updates}, {learner_steps} learner steps\n")
    return run


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = p.parse_args(argv)
    print(f"run dir: {train(Config.from_yaml(args.config, args.set))}")


if __name__ == "__main__":
    main()
