# Ludo RL

PPO agents for two-player Ludo, trained with self-play and against scripted
bots. The best agent wins **~64 % of games against `Milestone2`**, the course's
reference bot, and ~62 % against a hand-written heuristic (2000-game
evaluations, seats alternated).

This repo is a cleaned-up rewrite of a notebook project (Nov–Dec 2025). The
game rules, feature encoders and reward are unchanged and tested
bit-for-bit against the original code, so the original trained weights still
work. See [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) for the full history of
what was tried.

<img src="docs/img/board.png" width="360" alt="ppo82_league (red) vs the heuristic bot (yellow), mid-game">

## Results

Win rate of the agent, 2000 games each (1000 per seat), 95 % Wilson interval:

| Model | vs Milestone2 | vs heuristic | Notes |
|---|---|---|---|
| **`ppo82_league`** | **64.2 %** (62.1–66.3) | **61.7 %** (59.5–63.8) | 82-dim features, 50 M steps vs heuristic + 17.6 M self-play |
| `ppo82_finetuned_m2` | 63.0 % (60.9–65.1) | 60.1 % (57.9–62.2) | league model + 20 M steps vs Milestone2 |
| `ppo37_selfplay` | 52.2 % (50.0–54.4) | 50.8 % (48.6–53.0) | 37-dim features, older plain MLP |
| `ppo37_final90` | 51.6 % (49.4–53.8) | 47.6 % (45.4–49.8) | |
| heuristic bot | 51.1 % (49.0–53.3) | — | |
| random | 14.9 % (13.5–16.6) | — | |

* Playing greedily (`--greedy`, argmax instead of sampling) adds about 1–2
  points: `ppo82_league` 65.5 %, `ppo82_finetuned_m2` 65.4 % vs Milestone2.
* Fine-tuning against Milestone2 did not beat the model it started from.
* Milestone2 is roughly as strong as the simple heuristic bot.

Head-to-head (1000 games per pair, [docs/league.md](docs/league.md)): `ppo82_league`
beats `ppo82_finetuned_m2` 51.6 %, the 37-dim models 62–65 %, the heuristic 61.3 %.

A 2 M-step run of `configs/quick.yaml` (8 minutes on an RTX 5060 Ti, ~4 300
steps/s) already reaches ~56 % vs the heuristic in 200-game evals
([plot](docs/img/quick_run_metrics.png)); the original recipe needed tens of
millions of steps. Treat that as a promising sign, not a result, until a full
run confirms it.

## Setup (training PC, WSL Ubuntu)

The project **does not install torch**. It runs on the existing CUDA build in
the `GGM_env` conda env (torch 2.13 nightly, CUDA 13.0, Python 3.10). A small
venv on top of it adds only the optional extras:

```bash
# one-time
~/miniconda3/envs/GGM_env/bin/python -m venv --system-site-packages ~/venvs/ludo
source ~/venvs/ludo/bin/activate
python -c "import torch,numpy;print(f'torch=={torch.__version__}\nnumpy=={numpy.__version__}')" > constraints.txt
pip install -r requirements-extra.txt -c constraints.txt   # pygame, imageio, ... (cannot touch torch)
cp /mnt/d/ludo_reinforcement_learning/Project_With_Renderer/milestone2.so third_party/

# every session
source ~/venvs/ludo/bin/activate
python scripts/check_env.py      # versions, CUDA, milestone2
python -m pytest -q
```

Any Python ≥ 3.10 with torch, numpy, tqdm and pyyaml works. Only the
`milestone2` opponent needs exactly Python 3.10 (it is a compiled extension and
fails to import on 3.12). It is course material, so it is git-ignored; see
[third_party/README.md](third_party/README.md).

## Usage

```bash
# evaluate: one duel, or a round-robin table
python -m ludo_rl.evaluate models/ppo82_league.pt milestone2 -n 1000
python -m ludo_rl.evaluate --league models/*.pt heuristic -n 500 --out docs/league.md

# watch a game (headless; writes an mp4 or gif)
python -m ludo_rl.play models/ppo82_league.pt heuristic --out media/game.mp4

# train
python -m ludo_rl.train --config configs/quick.yaml                 # ~few minutes, sanity check
python -m ludo_rl.train --config configs/ppo82_league.yaml          # reproduce the best model (~10 h)
python -m ludo_rl.train --config configs/ppo82_finetune_m2.yaml     # fine-tune vs Milestone2
python -m ludo_rl.train --config configs/quick.yaml --set total_steps=5_000_000 lr=1e-4
python scripts/plot_metrics.py runs/quick                           # -> runs/quick/metrics.png
```

Policy specs anywhere a policy is expected: `random`, `heuristic`,
`milestone2`, or a checkpoint path.

Training writes `runs/<name>/` (git-ignored): `config.yaml`, `metrics.jsonl`,
`latest.pt`, `best.pt`, and `step_<N>M.pt`. Copy a run's checkpoint into
`models/` when it is worth keeping, and add its numbers to the table above.

## Layout

```
ludo_rl/
  game.py           Ludo engine (frozen rules: the models depend on them)
  features.py       observation encoders v1 (37-dim) and v2 (82-dim), shaped reward
  models.py         actor-critic networks (mlp, mlp_ln)
  normalization.py  running mean/std observation normaliser
  checkpoint.py     self-describing checkpoint format (encoder + arch + normaliser + meta)
  policies.py       random / heuristic / PPO / milestone2 behind one interface
  vec_env.py        batched training env with an opponent mix and self-play
  train.py          PPO trainer (YAML config, curriculum phases, eval, checkpoints)
  arena.py          head-to-head games, seat swapping, confidence intervals
  evaluate.py       CLI: duels and league tables
  render.py, play.py, board_layout.py, assets/   pygame renderer -> video
configs/            training recipes
models/             the four usable trained agents (~1.3 MB each)
scripts/            convert_legacy.py, plot_metrics.py, check_env.py
tests/              rules, encoder parity with the original code, policies, training smoke test
docs/EXPERIMENTS.md history of every approach tried and its results
notebooks/          the original training notebook, outputs included (historical record)
```

## The game

Two players, four pieces each, 2-player Ludo on the standard cross board
(players start 26 squares apart). A 6 is needed to leave the yard; a 6 grants
another roll, three 6s forfeit the turn. Landing on an opponent outside a safe
square sends it home and grants an extra roll, as does bringing a piece home.
The policy picks which piece to move; when several dice are pending, the first
legal die for that piece is used. An illegal move forfeits the game.

## Checkpoint format

`models/*.pt` are dicts with `features`, `arch`, `state_dict`, `obs_norm` and
`meta` (provenance and reported results), loaded with
`ludo_rl.checkpoint.load`. The notebook saved bare state dicts without the
observation-normaliser statistics the 82-dim models need;
`scripts/convert_legacy.py` rebuilt those statistics from 500 calibration games.
Converted models score the same as the notebook's own evaluations (64.2 % vs the
reported 64.7 %, and 63.0 % vs 63.0 %).

## Original files

The untouched original project, with ~200 checkpoints from abandoned feature
sets and its own venv (7.4 GB), is at
`D:\ludo_reinforcement_learning\Project_With_Renderer` on the training PC.
Only the models above can still be loaded: the encoders for the 17/29/30/54/68-dim
experiments were overwritten during the project.
