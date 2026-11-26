# What was wrong with the original PPO setup, and what `train_gpu` changes

Measured on the best original model (`ppo82_league`, 400 games vs the
heuristic) and the notebook logs.

## Diagnosis

### 1. The policy could not see or choose part of each move
The network chose only *which piece* (4 outputs) and only saw `roll[0]`.

| Situation (share of the agent's decisions) | |
|---|---|
| more than one die pending — the agent saw only the first | 17.7 % |
| the choice of die for the piece mattered, but the first die was always used | 15.5 % |
| an opponent piece was in its home column, encoded as "in the yard, 0 progress" (82-dim encoder bug: `opp_locs = ... if raw <= 50 else -1`) | 18.5 % |
| only one piece could move (no real choice) | 19.5 % |

### 2. The reward did not reward winning very sharply
Hand-tuned bonuses (+1.5 capture, +3 piece home, +0.8 home column, ...) plus
+20 for a win and **nothing for a loss**. A lost game still returned **+13**
on average (a won game +38.7). The critic explained only ~55 % of the return
variance (value loss 17 vs return variance 38), so advantages were noisy.

### 3. The PPO update took very few gradient steps
8 epochs × 1 full batch = **8 Adam steps per 65 536 samples**. Standard PPO
takes hundreds. Runs needed 50–100 M steps; the 68-dim run was at 39 % vs the
heuristic after 19.6 M steps.

### 4. Training setup
* The agent only ever played seat 0.
* 50 M steps against the heuristic alone, then self-play against only the
  latest copy (no history → strategy cycling).
* Fine-tuning started with entropy 0.5, which wrecked the pretrained policy
  (64 % → 31 % vs Milestone2 after 6.5 M steps) before it recovered to 63 %.
* Models were selected on 100-game evaluations (±10 % noise).
* 64 games stepped in a Python loop: ~4 000 steps/s, GPU nearly idle.

## Changes in `ludo_rl.train_gpu`

| Problem | Change |
|---|---|
| can't choose the die | action = (die value, piece), 24 slots, masked |
| blind spots in the input | `afterstate.encode`: full occupancy of both players incl. home columns, all pending dice |
| policy must learn move consequences from scratch | **afterstate policy**: each legal move is scored by the position it leads to (exact, computed by `apply_moves`); identical pieces get identical scores |
| reward | +1 win / −1 loss, plus potential-based shaping `0.5·(γΦ(s') − Φ(s))` with Φ = race lead; potential-based shaping provably leaves the optimal policy unchanged |
| 8 gradient steps per rollout | minibatch PPO: ~60 Adam steps per update (4 epochs × 32 k minibatches), KL early stop, LR annealing |
| one seat, one opponent | random seat every game; league = 50 % current self, 30 % pool of 64 past selves, 15 % heuristic, 5 % random |
| noisy selection | every 25 updates: 16 384 games vs heuristic + 4 096 vs random on the GPU (±0.8 %) |
| slow | batched PyTorch engine (`gpu_env.VecLudo`), 16 384 games at once, one move per game per tick, no GPU→CPU syncs inside a tick, only legal moves scored, bf16 |

Throughput on the RTX 5060 Ti: ~140 k learner decisions/s (vs ~4 k),
measured as 17.6 ms per tick for 16 384 games and 2.1 s per PPO update.

The engine is checked against the reference engine move-by-move with the same
dice (`tests/test_gpu_env.py`), and the reward bookkeeping is checked to put
exactly one ±1 on the last learner decision of every finished game.
