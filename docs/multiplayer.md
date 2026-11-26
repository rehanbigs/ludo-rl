# 3 and 4 players without retraining

Every network in this repository was trained on two-player games: its input is
"my four pieces, the opponent's four pieces, the dice". This page measures how
well those networks play with three or four colours, unchanged.

## How a 2-player network sees more opponents

Colours sit a quarter of the board apart (red, green, yellow, blue in turn
order; two players are red and yellow). A piece on a loop cell, counted from
the mover's start, is shown where a two-player opponent on that cell would be.
The input the network was trained on covers every cell but one: the cell just
before the opposite colour's start, which a two-player opponent never reaches.
A piece there is encoded halfway between its two neighbours. Safe cells (the
four starts and four stars) look the same from every start, so a capture means
the same thing it did in training.

Two ways to combine the opponents:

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

## Results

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

Reproduce (on the GPU, about 5 minutes):

```bash
python scripts/multi_tournament.py -n 32768 --json docs/data/multiplayer.json
```
