# Ludo RL

A reinforcement-learning agent for two-player Ludo. It wins **79.5%** of games
against Milestone 2, the course's reference bot, and **77.8%** against a
hand-written heuristic bot. It was trained with PPO on a batched Ludo engine
that runs 16,384 games at once on one RTX 5060 Ti.

<img src="docs/img/board.png" width="320" alt="A game in progress: red pieces, played by the agent, against yellow pieces, played by the heuristic bot">

- [Play in the browser](#play-in-the-browser)
- [Results](#results)
- [How the agent was trained](#how-the-agent-was-trained)
- [Setup](#setup) and [usage](#usage)
- [What changed from the notebook version](#what-changed-from-the-notebook-version)

## Play in the browser

Open [`web/index.html`](web/index.html) by double-clicking it. It runs offline:
the rules and the networks are ported to JavaScript and tested against the
Python code. Play against the two PPO agents, one trained for two-player games
and one for 2-4 players, or watch them play each other, with 2, 3 or 4 players.
A side panel
shows the probability the agent gives each legal move, its own estimate of its
winning chance, and how that estimate moved over the game. Details in
[`web/README.md`](web/README.md).

**3 and 4 players.** `ppo_multi` is one network for 2, 3 and 4 players: it
reads each rival with layers taken from PPO final and learns how much each one
counts. Fine-tuning on the GPU (30 minutes, then a 108-minute run) took its
4-player win rate against heuristic bots from 33.1% to 43.3% (fair share 25%)
and its 3-player rate from 48.3% to 55.5% (fair share 33%), with 2-player
strength unchanged.
See [3 and 4 players](docs/multiplayer.md).

## Results

![Win rate against Milestone 2 for each model](docs/img/results_vs_m2.png)

All numbers come from the original game engine: 2,000 games per matchup, with
the agent playing first in half of them. The ranges are 95% confidence
intervals. Ludo is mostly luck, so even random moves win about 15% of the time.

| Model | vs Milestone 2 | vs heuristic | Head-to-head |
|---|---|---|---|
| **`ppo_final`** (PPO, 256×2 network) | **79.5%** (77.7–81.3) | **77.8%** (76.0–79.6) | beats the notebook's best 66.2% |
| `ppo_multi` (2-4 players, fine-tuned from `ppo_final`) | 79.0% (78.2–79.8), 10,000 games | — | 50.3% vs `ppo_final` (GPU engine, 32,768 games) |
| `ppo_512x3` (PPO, larger network) | 77.1% (75.3–78.9) | 77.0% (75.1–78.7) | 50.9% vs `ppo_final` (GPU engine, 16,384 games) |
| `td_value_pilot` + lookahead | 78.9% (76.3–81.3) | 75.5% (72.7–78.1) | 1,000 games each |
| `ppo_gpu_pilot` (36 minutes of training) | 76.8% (74.8–78.5) | 75.4% (73.5–77.3) | 49.0% vs `ppo_final` |
| `ppo82_league` (notebook's best) | 64.2% (62.1–66.3) | 61.7% (59.5–63.8) | |
| Heuristic bot | 51.1% (49.0–53.3) | — | |

The two PPO models are within each other's error bars. `ppo_final` is the
smaller one (0.8 MB against 4.8 MB), so it is the one to ship.

## How the agent was trained

What each network reads and outputs, layer by layer, and every training term
explained: [How the PPO agents work](docs/architecture.md).

### The training loop

Each iteration plays 64 moves in each of 16,384 games, learns from the
agent's decisions in them, and goes again. Everything inside the box runs on
the GPU.

```mermaid
flowchart LR
    subgraph gpu["GPU"]
        direction LR
        E["16,384 games<br/>batched Ludo engine"] -->|"64 ticks"| B["Rollout buffer<br/>about 450k agent decisions"]
        B --> G["Advantages<br/>GAE, γ 0.999, λ 0.95"]
        G --> U["PPO update<br/>4 epochs of 32k minibatches"]
        U -->|"new weights"| E
    end
    U -->|"every 10 updates"| P["Pool of 64<br/>past versions"]
    P -->|"opponents"| E
    U -->|"every 25 updates"| V["Evaluation<br/>16,384 games vs heuristic"]
    V -->|"if best so far"| C[("best.pt")]
    classDef learner stroke:#c4412f,stroke-width:2px
    class U learner
```

A full run is 953 iterations, about 425 million agent decisions. The final
model took 124 minutes while sharing the GPU with the other runs.

### One tick: every game makes exactly one move

Games don't wait for each other. In every tick each game advances by one move
for whoever's turn it is, the agent or its opponent. Nothing waits on the
slowest game, and the GPU never sits idle.

```mermaid
flowchart TD
    S["Game state<br/>pieces, pending dice, whose turn"] --> Q{"Any legal move?"}
    Q -->|"no"| PASS["Pass the turn<br/>the other player rolls"]
    Q -->|"yes"| W{"Whose turn?"}
    W -->|"agent"| A["Agent samples a move<br/>stores state, move, probability, value"]
    W -->|"opponent"| O["Opponent picks a move<br/>current self, past self, heuristic or random"]
    A --> M["Apply the move on the GPU"]
    O --> M
    M --> R{"Game over?"}
    R -->|"yes"| F["Write +1 or −1 onto the agent's last decision<br/>start a new game with a random seat"]
    R -->|"no"| N["Next tick"]
    classDef learner stroke:#c4412f,stroke-width:2px
    class A learner
```

An agent transition runs from one of its decisions to its next decision in the
same game, however many opponent moves happen in between. Its reward is
written back when the next decision arrives or the game ends. Transitions
still open at the end of a rollout are bootstrapped from the critic's value.

### How the agent picks a move

The agent chooses both the die and the piece. For every legal move the engine
computes the exact board that move produces, and the network scores those
boards. Moves are chosen by those scores.

```mermaid
flowchart LR
    R["Roll: 6 and 3<br/>pieces: yard, 12, 30, 51"] --> L["Legal moves<br/>die × piece"]
    L --> M1["6: yard piece enters"]
    L --> M2["6: piece 12 to 18"]
    L --> M3["3: piece 30 to 33<br/>captures"]
    L --> M4["3: piece 51 to 54"]
    M1 --> A["Exact board<br/>after each move"]
    M2 --> A
    M3 --> A
    M4 --> A
    A --> N["Same network<br/>scores every board"]
    N --> S["Softmax over the scores<br/>sample a move"]
    classDef learner stroke:#c4412f,stroke-width:2px
    class N learner
```

Scoring the result of a move (the "afterstate") fits Ludo well. A move's
outcome is fully known before the next roll. Two pieces on the same square
produce the same board and so get the same score. And the agent can use the 3
first and the 6 second when that is better, which the old version could not do.

### The network

Two separate networks of the same shape. The actor scores boards after a move;
the critic estimates the expected result from the board before it.

```mermaid
flowchart LR
    subgraph actor["Actor: which move"]
        direction LR
        X1["Board after a move<br/>126 numbers"] --> A1["Linear 256<br/>LayerNorm, SiLU"] --> A2["Linear 256<br/>LayerNorm, SiLU"] --> A3["Score"]
    end
    subgraph critic["Critic: how good is this position"]
        direction LR
        X2["Board before the move<br/>126 numbers"] --> C1["Linear 256<br/>LayerNorm, SiLU"] --> C2["Linear 256<br/>LayerNorm, SiLU"] --> C3["Expected result<br/>between −1 and +1"]
    end
```

The 126 inputs describe the board from the point of view of the player to
move:

| Inputs | Count | What they hold |
|---|---|---|
| My pieces | 58 | How many of my pieces are in the yard, on each of the 51 track squares, in each of the 5 home-column squares and finished |
| Opponent's pieces | 59 | The same for the opponent: yard, the 52 loop squares in my numbering, their home column, finished |
| Pending dice | 6 | How many dice show each value |
| Bonus roll | 1 | Whether this move earns another roll, after a capture or bringing a piece home |
| Progress | 2 | Total squares travelled, mine and the opponent's |

### Reward

The agent is paid for winning, plus a small hint about the race.

```mermaid
flowchart LR
    D1["Decision t<br/>lead before"] -->|"agent moves, opponent replies"| D2["Decision t + 1<br/>lead after"]
    D2 --> H["Hint: 0.5 × (0.999 × lead after − lead before)"]
    D1 -.->|"if the game ends first"| T["+1 for a win, −1 for a loss<br/>minus 0.5 × lead before"]
```

`lead = (my squares travelled − opponent's squares travelled) / 228`, so it
runs from −1 to +1. The hint is potential-based shaping: over a whole game
the hints add up to almost exactly zero, so the agent cannot collect them
instead of winning. They only tell it sooner whether a move helped.

### Opponents

Every game slot has a fixed opponent type, and the agent's seat is drawn at
random for every game.

| Opponent | Share of games | Why |
|---|---|---|
| The current agent | 50% | Self-play: the opponent improves as the agent does |
| One of the last 64 snapshots | 30% | Keeps it from forgetting how to beat older strategies |
| Heuristic bot (GPU version) | 15% | A fixed, sensible style of play |
| Random moves | 5% | Odd positions the other opponents never reach |

### The PPO update

```mermaid
flowchart LR
    B["About 450k decisions<br/>from 64 ticks"] --> SH["Shuffle"] --> MB["14 minibatches<br/>of 32,768"] --> L["Clipped policy loss<br/>+ 0.5 × value loss<br/>− entropy bonus"] --> S["Adam step<br/>gradient clip 1.0"]
    S -->|"4 epochs, stop early if KL > 0.03"| SH
```

| Setting | Value |
|---|---|
| Games in parallel × ticks per rollout | 16,384 × 64 |
| Learning rate | 1e-3, falling linearly to 1e-4 |
| Discount γ, GAE λ | 0.999, 0.95 |
| Clip range, epochs, minibatch | 0.2, 4, 32,768 |
| Entropy bonus | 0.01, falling to 0.001 |
| Shaping weight | 0.5 |
| Precision | bf16 autocast, TF32 matrix multiplies |

Full configuration: [`configs/ppo_gpu.yaml`](configs/ppo_gpu.yaml).

### Training progress

![Win rate against the heuristic bot during training for three runs](docs/img/training_curves.png)

Most of the gain comes in the first 50 million decisions; after that it
creeps up by about a point per 100 million. A larger network (512×3) learns no
faster and ends at the same level. TD(λ) value learning, the backgammon
approach, is behind on its own (71%), but with one roll of lookahead search it
reaches 78.9% against Milestone 2. That points to search as the next step.

### Why it is fast

| | Notebook version | This version |
|---|---|---|
| Games in parallel | 64 | 16,384 |
| Where a move is computed | a Python loop, one game at a time | one batch of tensor operations for all games |
| GPU→CPU waits per tick | dozens | one, to gather the legal moves |
| Moves the network scores | all 4 pieces | only the legal moves |
| Agent decisions learned per second | about 4,000 | about 165,000 for a single run |

The batched engine is tested move by move against the original engine with
the same dice ([`tests/test_gpu_env.py`](tests/test_gpu_env.py)), so the rules
are identical.

## Setup

The project runs on the training PC in WSL and uses the existing CUDA build of
torch in the `GGM_env` conda environment (torch 2.13, CUDA 13.0, Python 3.10).
It never installs torch itself. A small venv on top of that environment adds
the optional extras:

```bash
# once
~/miniconda3/envs/GGM_env/bin/python -m venv --system-site-packages ~/venvs/ludo
source ~/venvs/ludo/bin/activate
python -c "import torch,numpy;print(f'torch=={torch.__version__}\nnumpy=={numpy.__version__}')" > constraints.txt
pip install -r requirements-extra.txt -c constraints.txt     # pygame, imageio, matplotlib, pytest
cp /mnt/d/ludo_reinforcement_learning/Project_With_Renderer/milestone2.so third_party/

# every session
source ~/venvs/ludo/bin/activate
python scripts/check_env.py      # versions, CUDA, milestone2
python -m pytest -q              # 30 tests
```

Any Python 3.10 or newer with torch, numpy, tqdm and pyyaml works. Only the
`milestone2` opponent needs exactly 3.10. It is course material, so it is
git-ignored; see [`third_party/README.md`](third_party/README.md).

## Usage

```bash
# train (writes runs/<name>/: metrics.jsonl, latest.pt, best.pt, resume.pt)
python -m ludo_rl.train_gpu --config configs/ppo_gpu.yaml
python -m ludo_rl.train_gpu --config configs/ppo_gpu.yaml --set name=try lr=5e-4 total_steps=300_000_000

# evaluate on the original engine, with 95% intervals
python -m ludo_rl.evaluate models/ppo_final.pt milestone2 -n 2000
python -m ludo_rl.evaluate --league models/ppo_final.pt models/ppo82_league.pt heuristic -n 1000

# compare checkpoints on the GPU, 16,384 games per pair
python scripts/gpu_tournament.py models/ppo_final.pt models/ppo_512x3.pt models/ppo_gpu_pilot.pt

# watch a game
python -m ludo_rl.play models/ppo_final.pt heuristic --out media/game.gif

# TD(lambda) value learning, and playing it with lookahead
python -m ludo_rl.train_td --config configs/td_gpu.yaml
python -m ludo_rl.evaluate search:models/td_value_pilot.pt milestone2 -n 1000
```

A policy can be `random`, `heuristic`, `milestone2`, a checkpoint path, or
`search:<checkpoint>`. Interrupted runs resume from `resume.pt`, and
[`scripts/supervise.sh`](scripts/supervise.sh) restarts unfinished runs after
WSL shuts down.

## Models

| File | What it is |
|---|---|
| `ppo_final.pt` | Final agent, PPO 256×2, 425M decisions |
| `ppo_512x3.pt` | Same recipe with a 512×3 network, equal strength |
| `ppo_gpu_pilot.pt` | The 36-minute pilot run |
| `ppo_multi.pt` | One network for 2, 3 and 4 players, fine-tuned from `ppo_final` (the web player's default) |
| `ppo_full4.pt` | Experiment: 4 players only, sees the whole table, trained from random weights; level with `ppo_multi` |
| `td_value_pilot.pt` | TD(λ) afterstate value network, best used with `search:` |
| `ppo82_league.pt`, `ppo82_finetuned_m2.pt`, `ppo37_*.pt` | Notebook-era models, converted |

## What changed from the notebook version

| | Notebook version | This version |
|---|---|---|
| What the agent sees | 82 hand-made features, first die only, opponent's home column hidden | Whole board, every pending die |
| What it decides | Which piece; the first die was always used | Die and piece, by scoring the resulting boards |
| Reward | Bonuses per event; a lost game still scored +13 | +1 or −1, plus shaping that cannot change the best strategy |
| Gradient steps | 8 per 65,536 decisions | About 56 per 450k decisions, minibatched |
| Opponents | Heuristic, then the latest self; always seat 0 | Self, past selves, heuristic, random; random seat |
| Evaluation | 100 games, about ±10% | 16,384 games during training, 2,000 at the end |

The full diagnosis, with the measurements behind each row, is in
[`docs/IMPROVEMENTS.md`](docs/IMPROVEMENTS.md). The history of the notebook
experiments is in [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

## Layout

```
ludo_rl/
  game.py         reference Ludo engine (frozen rules)
  gpu_env.py      batched engine on the GPU, same rules
  afterstate.py   board encoding, exact move results, actor-critic, CPU player
  train_gpu.py    PPO trainer: league, rollouts, GAE, minibatch updates, evaluation
  train_td.py     TD(lambda) afterstate value learning
  search.py       lookahead players over the exact dice distribution
  resume.py       resumable runs
  arena.py, evaluate.py, policies.py   matches and the evaluation command
  render.py, play.py                   game videos
  features.py, models.py, train.py, vec_env.py, checkpoint.py   notebook-era pipeline, kept for the old models
configs/          training recipes
models/           trained agents
scripts/          gpu_tournament, make_figures, summarize_runs, supervise, convert_legacy, check_env
tests/            engine parity, rules, credit assignment, resume, policies
docs/             IMPROVEMENTS.md, EXPERIMENTS.md, figures and their data
notebooks/        the original training notebook, kept as a record
```
