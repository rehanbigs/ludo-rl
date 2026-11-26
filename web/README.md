---
title: Ludo RL
colorFrom: red
colorTo: yellow
sdk: static
app_file: index.html
pinned: false
short_description: Play Ludo against reinforcement-learning agents (2-4 players)
---

# Ludo RL in the browser

Play Ludo with 2, 3 or 4 players against the agents trained in this repository,
or watch them play each other, and see how each one weighs its moves. Everything runs in the browser: the rules and the
neural networks are ported to JavaScript, and no server is needed.

## Play

Open `index.html` by double-clicking it. It works offline.

- Press **Roll** (or Space), then click one of your red pieces (or press 1–4).
  The number on each piece matches the log and the agent panel.
- When a roll gives you no legal move, the turn passes on after a second, as the
  rules require.
- Choose the opponent on the left. The percentage is its win rate against
  Milestone 2, the course's reference bot, over 2,000 games.
- **Players**: 2 (red and yellow), 3 (red, green, yellow) or 4. You are always
  red. With more than one agent, pick a colour above the list, then click the
  model for it; the dots next to each model show which colours it plays.
- **Agent vs agent**: switch the mode to watch the agents play each other.
  Pause and resume with the main button or Space; Fastest pace finishes a game
  in about a minute.

- **Pieces out at start**: begin with no pieces out (the standard game), one
  piece each on its start square, or all four, to skip the opening.
- "Score and dice" keeps wins for the session and resets the dice statistics at
  every new game.

## Are the dice fair?

Yes. Every die, yours and the agent's, comes from one function (`fairDie` in
`js/ludo.js`): the browser's cryptographic generator with rejection sampling, so
each face is exactly 1/6. The agents only receive the board and the dice already
rolled; their only output is which move to make. The page counts every die each
side rolls in "Score and dice".

Measured by `tests/dice.test.js`:

| | Dice | Sixes | Average |
|---|---|---|---|
| The die alone | 600,000 | 16.6% | 3.500 |
| PPO final, over 400 games vs the heuristic bot | 35,234 | 16.6% | 3.485 |
| Its opponent in those games | 34,026 | 17.0% | 3.504 |

No difference between the sides (chi-square 3.65 on 5 degrees of freedom; 11.07
would be significant). The agent won 77.5% of those games with slightly worse
dice. Split by result instead of by side, winners rolled more sixes (17.6%
against 15.9%): whoever wins tends to look lucky, and the agent wins most games.

## Opponents

| Opponent | What it is | vs Milestone 2 |
|---|---|---|
| PPO 2–4 players | PPO final fine-tuned on 2-4 player games (the default) | 79.0% |
| PPO final | Afterstate PPO policy, 425M decisions | 79.5% |
| TD(λ) + lookahead | Value network that averages over the next roll | 78.9% |
| PPO 512×3 | Larger network, same recipe | 77.1% |
| PPO pilot | 36 minutes of training | 76.8% |
| Heuristic bot | Hand-written rules | 51.1% |
| Random | Any legal move | 14.9% |

## 3 and 4 players

**PPO 2–4 players** is one network trained for every table size: it reads each
rival with shared layers and learns how much each one counts. On the GPU, over
32,768 games per setting against heuristic bots:

| | 2 players | 3 players | 4 players |
|---|---|---|---|
| PPO 2–4 players | 76.6% | 55.5% | 43.3% |
| PPO final | 75.9% | 48.3% | 33.1% |
| TD value (without lookahead) | 70.7% | 45.9% | 32.9% |
| Fair share | 50% | 33% | 25% |

Its panel shows a real winning chance for the table and a **Watching** row: how
much attention it gives each rival when judging its position. The other agents
were trained on two-player games; with more players they score each move
against every rival separately and add the scores up (PPO) or average them
(TD). Their estimates stay on the two-player scale, so read them as trends.
With more players the safe squares are the four starts and four stars. Details
in [docs/multiplayer.md](../docs/multiplayer.md).

## What the agent panel shows

- **Move probabilities.** For PPO agents: the probability the policy gives each
  legal move, with the chosen one highlighted. Pieces on the same square make
  the same move, so they are listed together. For the TD agent: the winning
  chance it predicts after each move.
- **Its winning chance.** The agent's own estimate for the position. For PPO it
  comes from the critic; for TD it is the value of the chosen move. The dashed
  line on the chart is a fair share (50%, or 1/players for PPO 2–4 players).
- **Watching** (PPO 2–4 players, 3-4 players): how much its critic's attention
  goes to each rival.
- **Over the game.** That estimate after every agent move. Hover for values,
  click a point (or an agent line in the move log) to see that decision again.
  Hollow points are captures.
- On the board, faint rings mark the squares the agent is considering, sized by
  how much it prefers each one.

## How it is built

| File | Contents |
|---|---|
| `js/ludo.js` | Rules, board encoding, exact move results, network forward pass, all agents |
| `js/app.js` | Board drawing, turn flow, agent panel and chart |
| `models/*.js` | Network weights (base64 float32), exported from the PyTorch checkpoints |
| `data/data.js` | Board geometry and the opponent list |
| `fonts/` | Instrument Sans and IBM Plex Mono, bundled for offline use (OFL) |

Rebuild the model files after training a new model, from the repository root:

```bash
python scripts/export_web.py
```

## Tests

```bash
node web/tests/parity.test.js   # JS engine and networks match the Python code
node web/tests/games.test.js    # full games for every opponent, 2-4 players: legal moves, timing
node web/tests/dice.test.js     # the die is uniform and both sides get the same dice
node web/tests/board.test.js    # drawing paths trace the board: no jumps, home lanes clean
node web/tests/multi.test.js    # 3 and 4 players: engine, move scores and PPO 2–4 players match ludo_rl/multi.py
```

The parity test replays 40 recorded games move by move with the same dice, and
compares encodings, move results and network outputs on 150 positions with the
Python implementation (worst difference about 2e-5).

## Publishing as a Hugging Face Space

This folder is a complete static Space: the front matter at the top of this
file is the Space configuration. Create a Space with the Static SDK and push
the contents of `web/` to it.
