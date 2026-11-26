# 3 and 4 players

Every network in this repository was first trained on two-player games: its
input is "my four pieces, the opponent's four pieces, the dice". This page
covers two steps:

1. [Without retraining](#without-retraining): the 2-player networks, unchanged,
   with a hand-written rule for combining the opponents.
2. [Fine-tuned for 2-4 players](#fine-tuned-for-2-4-players): one network that
   learns how to combine the opponents, trained for 30 minutes on the GPU.

| Win rate vs heuristic bots | 2 players | 3 players | 4 players |
|---|---|---|---|
| **`ppo_multi`** (fine-tuned, 30 min) | **76.3%** | **52.9%** | **39.9%** |
| `ppo_final`, opponents scored separately | 75.9% | 48.3% | 33.1% |
| Fair share | 50% | 33% | 25% |

32,768 games per cell, GPU engine, greedy play, the agent rotating through all
seats with heuristic bots in the others.

## Without retraining

### How a 2-player network sees more opponents

Colours sit a quarter of the board apart (red, green, yellow, blue in turn
order; two players are red and yellow). A piece on a loop cell, counted from
the mover's start, is shown where a two-player opponent on that cell would be.
The input the network was trained on covers every cell but one: the cell just
before the opposite colour's start, which a two-player opponent never reaches.
A piece there is encoded halfway between its two neighbours. Safe cells (the
four starts and four stars) look the same from every start, so a capture means
the same thing it did in training.

Two hand-written ways to combine the opponents:

- **Merged.** All opponents become one opponent with 8 or 12 pieces. Simple,
  but the network sees piece counts it never saw in training.
- **Per opponent.** Each move's result is scored against every opponent
  separately, as a real two-player position, and the scores are combined. For a
  policy the logits are summed (the policies are multiplied: a move has to look
  good against every rival). For a value network the values are averaged.

The rules are in [`ludo_rl/multi.py`](../ludo_rl/multi.py) (batched on the GPU)
and [`web/js/ludo.js`](../web/js/ludo.js). They match move for move: with two
players the engine reproduces the original one exactly (`tests/test_multi.py`),
and the browser code matches the Python code on recorded 3- and 4-player games
(`web/tests/multi.test.js`).

### Results

32,768 games per row on the GPU, greedy play. The agent plays against heuristic
bots in every other seat, rotating through all seats. A fair share is 1/players.

| Agent | 2 players | 3 players | 4 players |
|---|---|---|---|
| PPO final, per opponent | 75.9% | **47.9%** | **33.4%** |
| PPO final, merged | 75.9% | 41.7% | 24.8% |
| PPO 512×3, per opponent | 76.0% | 48.6% | 33.8% |
| PPO pilot, per opponent | 74.6% | 47.7% | 33.0% |
| TD value, per opponent (mean) | 70.7% | 45.9% | 32.9% |
| TD value, per opponent (worst rival) | 70.7% | 35.2% | 19.0% |
| TD value, merged | 70.7% | 39.4% | 24.0% |
| Fair share | 50% | 33% | 25% |

At one 4-player table: PPO final per opponent 42.0%, PPO final merged 29.5%,
heuristic 26.8%, random 1.6%.

- Scoring per opponent is clearly better than merging: about 1.4 times a fair
  share with 3 and 4 players, while merged play at 4 players is no better than
  the heuristic bot.
- For value networks, average over rivals. Guarding against the worst rival
  makes the agent too defensive and it falls below the heuristic bot.
- The edge shrinks as players are added: 1.5 times a fair share with 2 players,
  about 1.4 with 3 and 1.3 with 4. Some of that is the game, where more of the
  outcome is decided by other players' moves. Some is the networks, which never
  saw threats coming from several directions. Training on 3- and 4-player games
  is the way to find out how much of each.

The win-chance estimates the agents show stay on their two-player scale: read
them as trends, not probabilities.

## Fine-tuned for 2-4 players

The per-opponent rule above is ours, not learned: every rival counts the same,
so an agent facing one opponent with a single piece left and two opponents
still in the yard averages "losing badly" with "doing fine". A trained network
should decide how much each rival matters.

### The network

[`SeatedActorCritic`](../ludo_rl/multi.py) reads up to three rivals in turn
order. For each rival, the same layers read "me against this rival" (the
2-player encoding plus how many turns until that rival moves and the number of
players). A learned attention weighs the rivals and a learned mixer combines
them; the actor scores each legal move's result, the critic the position.

```mermaid
flowchart LR
    M[My pieces, dice] --> P1[Me vs rival 1]
    M --> P2[Me vs rival 2]
    M --> P3[Me vs rival 3]
    P1 & P2 & P3 --> S[Shared layers<br/>from PPO final]
    S --> A[Learned attention<br/>how much each rival counts]
    S --> X[Learned mixer]
    A & X --> O[Move score / position value]
```

It starts from `ppo_final`'s weights with the attention at "equal" and the
mixer at zero. At that point it plays 2-player games exactly like `ppo_final`
and 3-4 player games exactly like the per-opponent rule
(`tests/test_multi.py`). Training then changes everything, attention and mixer
included. The same network plays 2, 3 and 4 players; nothing outside it
combines the rivals.

### Training

[`ludo_rl/train_multi.py`](../ludo_rl/train_multi.py): PPO on 16,384 games at
once (4,096 with 2 players, 6,144 each with 3 and 4). The reward is +1 for the
winner and -1/(players-1) for everyone else, so a 2-player game keeps its
+1/-1; shaping uses the race lead over the leading rival. Half the games are
pure self-play (every seat learns), the rest put the learner in one seat
against past versions, heuristic bots or random players.

30 minutes on an RTX 5060 Ti, 77M decisions, evaluations included. The run's
checks against heuristic bots (8,192 games each):

| Minutes | Decisions | 2 players | 3 players | 4 players |
|---|---|---|---|---|
| 0 | 0 | 76.1% | 48.8% | 33.1% |
| 7 | 17M | 76.8% | 50.5% | 36.0% |
| 14 | 35M | 76.7% | 51.1% | 38.8% |
| 21 | 52M | 76.0% | 52.6% | 38.1% |
| 28 | 70M | 75.9% | 53.3% | 40.4% |

The 3- and 4-player curves had not flattened when the budget ran out.

### Results

32,768 games per row; at a shared table the four seats rotate.

| | 2 players | 3 players | 4 players |
|---|---|---|---|
| `ppo_multi` vs heuristic bots | 76.3% | 52.9% | 39.9% |
| `ppo_final` (per opponent) vs heuristic bots | 75.9% | 48.3% | 33.1% |
| `ppo_multi` vs random players | 96.5% | 91.2% | 86.9% |
| Same table: `ppo_multi` / `ppo_final` | 50.1% / 49.9% | 46.4% / 35.5% (heuristic 18.1%) | 46.2% / 31.9% (heuristic 20.8%, random 1.1%) |

Against Milestone 2 in the original engine (2,000 games each, same settings):
`ppo_multi` 77.9% (76.0-79.7), `ppo_final` 79.3% (77.5-81.1). The intervals
overlap, and on the GPU the two are even head to head (50.1%), so fine-tuning
for more players cost nothing measurable at two.

- With 4 players the fine-tuned network wins 1.6 times a fair share, against
  1.3 for the 2-player network with the hand-written rule. Its edge at 4
  players is now as large as the 2-player agent's edge at 2 (1.5).
- At a shared 4-player table it wins 46% of games against `ppo_final`'s 32%.
- Its critic is trained on N-player outcomes, so the web player shows its
  estimate as a real winning chance, and shows the attention: how much it is
  watching each rival.

Reproduce (on the GPU):

```bash
python -m ludo_rl.train_multi --minutes 30                    # writes runs/multi_ft/best.pt
cp runs/multi_ft/best.pt models/ppo_multi.pt
python scripts/multi_tournament.py -n 32768 --json docs/data/multiplayer.json
python -m ludo_rl.evaluate models/ppo_multi.pt milestone2 -n 2000
```
