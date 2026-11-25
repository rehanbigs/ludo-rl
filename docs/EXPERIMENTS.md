# Experiment history (Nov – Dec 2025)

The project was originally developed in a single Jupyter notebook
(`notebooks/training_log.ipynb`, 79 cells, kept with its outputs as the lab
record). This page summarises what was tried, in order, with the numbers the
notebook printed. Win rates are the agent's share of games, with seats swapped
half-way. "M2" is `Policy_Milestone2`, the course's compiled reference bot.

The notebook imports module names that no longer exist (`state_utils_worked`,
`ppo_agent_worked`, `parallel_env_*`), so it is history, not something to re-run.
Use `ludo_rl` instead.

## Baselines

| Matchup | Win rate | Games |
|---|---|---|
| random vs random | 52.7 % (P0) | 1000 |
| random vs heuristic | 13.8 % | 1000 |
| random vs M2 | 15.3 % | 1000 |

## 1. Single-env DQN (17-dim state) — cells 1–17

Small MLP Q-network, epsilon-greedy, replay buffer, one game at a time.

| Run | Result |
|---|---|
| 2 000 episodes | 46.8 % / 49.4 % vs random (no better than chance) |
| 10 000 episodes, lr 5e-4 | 52.1 % vs random |
| 10 000 episodes, batch 128 | **67.0 % / 68.2 % vs random** |
| fine-tune vs heuristic | crashed: state size changed from 17 to 29 under the saved model |

## 2. PPO, first attempts (29/37-dim) — cells 18–21, 27–40

* Single-env PPO (`ludo_ppo.pth`, 29-dim): 47.5 % vs random.
* 64 parallel envs, 37-dim features, 5–10 M steps, several reward / LR / gamma
  variants: **7–20 % vs heuristic** — all worse than random play would suggest
  against a weaker opponent. Comments in the notebook call the policies
  "cowardly" (refusing to leave safe squares).

## 3. Parallel dueling DQN (37-dim) — cells 22–26

| Model | Steps | vs heuristic |
|---|---|---|
| `ludo_dqn_final.pth` | 1 M | 40.1 % |
| `ludo_dqn_final_better.pth` | 2 M | 9.8 % |

DQN was abandoned after this.

## 4. PPO with GAE fixed (37-dim, `ppo37`) — cells 41–54

Proper GAE + bootstrapping made PPO work. A chain of 5–10 M-step runs, each
resuming from the last:

| Model | vs heuristic | vs M2 (1000 games, cell 54) |
|---|---|---|
| run 1 (100 games) | 41.0 % | |
| `ludo_ppo_final_84.pth` | 47.7 % | 44.0 % |
| `ludo_ppo_final_87.pth` | 51.2 % | 50.9 % |
| `ludo_ppo_final_90.pth` | | 52.1 % (52.4 % in cell 51) |
| `ludo_ppo_mixed(_final).pth` (mixed opponents) | | 42.6 / 44.5 % |
| `ludo_ppo_selfplay.pth` (20 M self-play from final_90) | | **54.1 %** |
| `ludo_ppo_selfplay_final.pth` | 38 % (100 games) | 52.2 % |

The `_84/_87/_90` suffixes are not win rates; their meaning is not recorded.

## 5. 54-dim self-play (`checkpoint_*M.pth`) — cells 58–70

New 54-dim encoder (code since overwritten), self-play with periodic
evaluation, run up to 100 M steps, plus two variants (`*_reward_func`: new
reward, `*_scratch`: from scratch with entropy schedule).

* vs heuristic during training: 51–58 %, vs random 84–94 %.
* `checkpoint_79M.pth`: **60.4 % vs M2**; `checkpoint_100M.pth`: lower.
* reward-function and scratch variants plateaued at 43–51 % vs heuristic.

These 200 checkpoints are still on `D:\` but **cannot be used**: the 54-dim
encoder no longer exists.

## 6. 68-dim with observation normalisation — cells 71–74

LayerNorm actor-critic + running mean/std normalisation of inputs. 29 M steps,
50 % vs heuristic; `optimized_latest.pth` scored 47.3 % vs M2 when evaluated
*without* input normalisation and 61.4 % once the evaluation normalised inputs
like training did — the first sign that the missing statistics matter. Encoder lost too.

## 7. 82-dim league (`ppo82_league`) — cell 75 ⭐

The final architecture: `features.v2` (82 dims), `mlp_ln` actor-critic, obs
normalisation, reward `features.shaped_reward`, 64 envs × 1024 steps, 8 epochs
full-batch, gamma 0.995, entropy 0.1 → 0.01.

* 0–50 M steps vs heuristic, then self-play (stopped at 67.6 M, ~10.5 h).
* Eval vs heuristic during training climbed to 63 %.
* `optimized_latest_82.pth`: **64.7 % vs M2** (1000 games).

## 8. Fine-tuning vs M2 (`ppo82_finetune_m2`) — cells 77–78

Start from the league model, 20 M steps only against M2, lr 1e-4, entropy
0.5 → 0.005 over 10 M steps (~6 h).

* Training-time eval vs M2: 31 % → 54 % → 70 % (100-game evals).
* `finetuned_final.pth`: **63.0 % vs M2** (1000 games), i.e. no better than the
  league model it started from.

## Known problems in the notebook-era code (fixed in `ludo_rl`)

1. **Normalisation statistics were never saved.** The 82/68-dim models were
   evaluated by re-learning the statistics online during the evaluation games,
   so results depended on the first few games. `ludo_rl` stores them in the
   checkpoint; the legacy models were given calibrated statistics by
   `scripts/convert_legacy.py`.
2. **Checkpoints did not say which encoder they needed.** Seven encoder sizes
   (17, 29, 30, 37, 54, 68, 82) were used over time, all called
   `get_state_vector` in a file that was edited in place, so most old
   checkpoints are now unusable. `ludo_rl` checkpoints record encoder,
   architecture and normaliser.
3. **Junk transitions at episode end.** After a game ended the learner was
   asked to act on the terminal state, and that sample was trained on with a
   value bootstrapped from the next game. `vec_env.LeagueEnv` resets in the
   same step.
4. **Forced passes were trained on.** States with no legal move were given to
   the policy with an all-illegal mask (uniform random). They are skipped now.
5. **The learner only ever played seat 0.** `random_seat: true` is available
   (off in the reproduction configs, to match the original recipe).
6. **No statistical error bars.** 100-game evals have about ±10 % 95 % CI;
   `ludo_rl.evaluate` reports Wilson intervals.
