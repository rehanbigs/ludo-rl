"""PPO training.

    python -m ludo_rl.train --config configs/ppo82_league.yaml [--set key=value ...]

Writes everything to ``runs/<name>/``: ``config.yaml``, ``metrics.jsonl``,
``latest.pt``, ``best.pt`` (best win rate against the first ``eval.opponents``
entry) and periodic ``step_<N>M.pt`` checkpoints.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import torch
import yaml
from tqdm import tqdm

from ludo_rl import checkpoint
from ludo_rl.arena import duel
from ludo_rl.features import get_encoder
from ludo_rl.models import ActorCritic
from ludo_rl.normalization import RunningMeanStd
from ludo_rl.policies import PPOPolicy, make_policy, seed_everything
from ludo_rl.vec_env import LeagueEnv, SelfPlayOpponent


@dataclass
class Config:
    name: str = "run"
    features: str = "v2"
    arch: str = "mlp_ln"
    hidden: tuple = (512, 256)
    init_from: str | None = None          # checkpoint to start from (weights + obs_norm)

    total_steps: int = 100_000_000        # agent decisions summed over all envs
    num_envs: int = 64
    rollout_len: int = 1024               # steps per env per update
    lr: float = 3e-4
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip: float = 0.2
    epochs: int = 8
    minibatches: int = 1                  # 1 = full-batch updates (as in the original runs)
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    entropy_start: float = 0.1
    entropy_end: float = 0.01
    entropy_decay_steps: int = 30_000_000

    # Opponent curriculum: list of {"until": step, "opponents": {name: weight}}.
    # Names: random | heuristic | milestone2 | selfplay | <checkpoint path>.
    phases: list = field(default_factory=lambda: [{"until": None, "opponents": {"heuristic": 1.0}}])
    selfplay_pool_prob: float = 0.0
    random_seat: bool = False
    loss_penalty: float = 0.0

    eval_every: int = 3_276_800
    eval_games: int = 200
    eval_opponents: list = field(default_factory=lambda: ["heuristic"])
    save_every: int = 1_000_000
    seed: int | None = 0
    device: str = "auto"
    runs_dir: str = "runs"

    @classmethod
    def from_yaml(cls, path: str | None, overrides: list[str]) -> "Config":
        data = yaml.safe_load(Path(path).read_text()) if path else {}
        for item in overrides:
            key, value = item.split("=", 1)
            data[key] = yaml.safe_load(value)
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        cfg = cls(**data)
        cfg.hidden = tuple(cfg.hidden)
        return cfg


def ppo_update(model, optimizer, cfg: Config, batch: dict, entropy_coef: float) -> dict:
    adv = batch["adv"]
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    n = adv.shape[0]
    stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "clip_frac": 0.0}
    count = 0
    for _ in range(cfg.epochs):
        order = torch.randperm(n, device=adv.device) if cfg.minibatches > 1 else torch.arange(n, device=adv.device)
        for idx in order.chunk(cfg.minibatches):
            logp, value, entropy = model.evaluate(batch["obs"][idx], batch["act"][idx], batch["mask"][idx])
            ratio = torch.exp(logp - batch["logp"][idx])
            surr = torch.min(ratio * adv[idx], ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv[idx])
            policy_loss = -surr.mean()
            value_loss = (value.squeeze(-1) - batch["ret"][idx]).pow(2).mean()
            loss = policy_loss + cfg.value_coef * value_loss - entropy_coef * entropy.mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()
            stats["policy_loss"] += policy_loss.item()
            stats["value_loss"] += value_loss.item()
            stats["entropy"] += entropy.mean().item()
            stats["clip_frac"] += ((ratio - 1).abs() > cfg.clip).float().mean().item()
            count += 1
    return {k: v / count for k, v in stats.items()}


def _phase_at(cfg: Config, step: int) -> dict:
    for phase in cfg.phases:
        if phase.get("until") is None or step < phase["until"]:
            return phase["opponents"]
    return cfg.phases[-1]["opponents"]


def evaluate(model, features, obs_norm, opponents: list[str], n_games: int) -> dict:
    me = PPOPolicy.from_model(model, features, obs_norm, name="agent")
    return {f"eval/{name}": duel(me, make_policy(name), n_games, progress=False).win_rate for name in opponents}


def train(cfg: Config) -> Path:
    seed_everything(cfg.seed)
    device = torch.device("cuda" if cfg.device == "auto" and torch.cuda.is_available() else
                          ("cpu" if cfg.device == "auto" else cfg.device))
    run_dir = Path(cfg.runs_dir) / cfg.name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump({**asdict(cfg), "hidden": list(cfg.hidden)}, sort_keys=False))

    encode, dim = get_encoder(cfg.features)
    model = ActorCritic(dim, arch=cfg.arch, hidden=cfg.hidden).to(device)
    obs_norm = RunningMeanStd(dim, device)
    if cfg.init_from:
        init_model, init_features, init_norm, _ = checkpoint.load(cfg.init_from, device)
        if init_features != cfg.features or init_model.arch != cfg.arch:
            raise ValueError(f"init_from uses {init_features}/{init_model.arch}, config says {cfg.features}/{cfg.arch}")
        model.load_state_dict(init_model.state_dict())
        if init_norm is not None:
            obs_norm = init_norm
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    names = {name for phase in cfg.phases for name in phase["opponents"]}
    opponents = {}
    for name in names:
        if name == "selfplay":
            opponents[name] = SelfPlayOpponent(model, encode, obs_norm, pool_prob=cfg.selfplay_pool_prob)
            opponents[name].sync(model.state_dict())
        else:
            opponents[name] = make_policy(name)
    envs = LeagueEnv(cfg.num_envs, encode, obs_norm, device, opponents, _phase_at(cfg, 0),
                     random_seat=cfg.random_seat, loss_penalty=cfg.loss_penalty)

    T, N = cfg.rollout_len, cfg.num_envs
    buf = {
        "obs": torch.zeros(T, N, dim, device=device),
        "act": torch.zeros(T, N, dtype=torch.long, device=device),
        "logp": torch.zeros(T, N, device=device),
        "rew": torch.zeros(T, N, device=device),
        "done": torch.zeros(T, N, device=device),
        "mask": torch.zeros(T, N, 4, device=device),
        "val": torch.zeros(T, N, device=device),
    }

    obs = envs.reset()
    step, update, next_save, next_eval = 0, 0, cfg.save_every, cfg.eval_every
    best = -1.0
    current_phase = _phase_at(cfg, 0)
    log = (run_dir / "metrics.jsonl").open("a")
    pbar = tqdm(total=cfg.total_steps, unit="step", dynamic_ncols=True)
    start = time.time()

    while step < cfg.total_steps:
        phase = _phase_at(cfg, step)
        if phase != current_phase:
            envs.set_weights(phase)
            current_phase = phase
            pbar.write(f"[{step:,}] opponents -> {phase}")

        wins = games = 0
        model.eval()
        for t in range(T):
            mask = envs.masks()
            with torch.no_grad():
                act, logp, val = model.act(obs, mask)
            next_obs, rew, done, info = envs.step(act)
            buf["obs"][t], buf["act"][t], buf["logp"][t] = obs, act, logp
            buf["rew"][t], buf["done"][t], buf["mask"][t], buf["val"][t] = rew, done, mask, val.squeeze(-1)
            wins += info["wins"]
            games += info["games"]
            obs = next_obs
        step += T * N
        pbar.update(T * N)

        with torch.no_grad():
            next_val = model.critic_net(obs).squeeze(-1)
        adv = torch.zeros_like(buf["rew"])
        gae = torch.zeros(N, device=device)
        for t in reversed(range(T)):
            nv = next_val if t == T - 1 else buf["val"][t + 1]
            not_done = 1.0 - buf["done"][t]
            delta = buf["rew"][t] + cfg.gamma * nv * not_done - buf["val"][t]
            gae = delta + cfg.gamma * cfg.gae_lambda * not_done * gae
            adv[t] = gae
        ret = adv + buf["val"]

        frac = min(1.0, step / max(cfg.entropy_decay_steps, 1))
        ent = cfg.entropy_start + frac * (cfg.entropy_end - cfg.entropy_start)
        model.train()
        flat = {
            "obs": buf["obs"].view(-1, dim), "act": buf["act"].view(-1), "logp": buf["logp"].view(-1),
            "mask": buf["mask"].view(-1, 4), "adv": adv.view(-1), "ret": ret.view(-1),
        }
        stats = ppo_update(model, optimizer, cfg, flat, ent)
        update += 1
        if "selfplay" in opponents:
            opponents["selfplay"].sync(model.state_dict())

        record = {
            "step": step, "update": update, "time": round(time.time() - start, 1),
            "train_win_rate": wins / games if games else None, "games": games,
            "mean_reward": buf["rew"].mean().item(), "entropy_coef": ent, **stats,
        }
        meta = {"step": step, "config": cfg.name}

        if step >= next_eval or step >= cfg.total_steps:
            next_eval += cfg.eval_every
            model.eval()
            record.update(evaluate(model, cfg.features, obs_norm, cfg.eval_opponents, cfg.eval_games))
            score = record[f"eval/{cfg.eval_opponents[0]}"]
            pbar.write(f"[{step:,}] " + " | ".join(f"{k} {100 * v:.1f}%" for k, v in record.items() if k.startswith("eval/")))
            if score > best:
                best = score
                checkpoint.save(run_dir / "best.pt", model, cfg.features, obs_norm, {**meta, "eval": score})
        if step >= next_save:
            next_save += cfg.save_every
            checkpoint.save(run_dir / f"step_{step // 1_000_000}M.pt", model, cfg.features, obs_norm, meta)

        checkpoint.save(run_dir / "latest.pt", model, cfg.features, obs_norm, meta)
        log.write(json.dumps(record) + "\n")
        log.flush()
        twr = record["train_win_rate"]
        pbar.set_description(f"win {100 * twr:.1f}% ent {ent:.3f}" if twr is not None else f"ent {ent:.3f}")

    pbar.close()
    log.close()
    return run_dir


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", help="YAML config (see configs/)")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config values")
    args = parser.parse_args(argv)
    cfg = Config.from_yaml(args.config, args.set)
    print(f"run dir: {train(cfg)}")


if __name__ == "__main__":
    main()
