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

Play Ludo with 2, 3 or 4 players against agents trained with reinforcement
learning (PPO), or watch them play each other, and see how each one weighs its
moves. Everything runs in the browser: the rules and the neural networks are
ported to JavaScript, and no server is needed. A downloaded copy works offline:
open `index.html`.

## The agents

| Agent | Trained for | vs heuristic bots, 2 players | 3 players | 4 players |
|---|---|---|---|---|
| **PPO · multiplayer** (the default) | 2, 3 and 4 player games | 76.6% | 55.5% | 43.3% |
| **PPO · 2 players** | two-player games | 75.9% | 48.3% | 33.1% |
| Heuristic bot | hand-written rules: finish, capture, enter, run | – | – | – |
| Random | any legal move | 11.2% | 3.3% | 1.6% |
| Fair share | | 50% | 33% | 25% |

Win rates are against heuristic bots in every other seat, over 32,768 games per
cell, with the agent rotating through every seat.

- **PPO · 2 players** reads "my four pieces, the opponent's four pieces, the
  dice" and scores the board each legal move leads to. With more players it
  scores each move against every rival separately and adds the scores up.
- **PPO · multiplayer** starts from the 2-player network and was trained further
  on 2-4 player games. It reads every rival with the same layers and learns how
  much each one counts (attention), so its estimate is a real winning chance for
  the table.

## Play

- **You vs agent**: press **Roll** (or Space), then click one of your red pieces
  (or press 1–4). The number on each piece matches the log and the agent panel.
  When a roll gives you no legal move, the turn passes on after a second.
- **Agent vs agent**: nothing moves until you press **Start**. Pause and resume
  with the same button or Space; the Fastest pace finishes a game in about a
  minute.
- **Players**: 2 (red and yellow), 3 (red, green, yellow) or 4. You are always
  red. With more than one agent, pick a colour above the list, then click the
  agent for it; the dots next to each agent show which colours it plays. The
  percentage next to each agent is its win rate against heuristic bots at the
  selected table size.
- **Pieces out at start**: none (the standard game), one piece each on its start
  square, or all four, to skip the opening.
- **Score and dice** keeps wins for the session and counts every die rolled in
  the current game.

## What the agent panel shows

- **Move probabilities**: the probability the policy gives each legal move, with
  the chosen one highlighted. Pieces on the same square make the same move, so
  they are listed together.
- **Its winning chance**: the agent's own estimate, from its critic. The dashed
  line on the chart is a fair share. PPO · 2 players was trained on two-player
  games, so with more players read its estimate as a trend.
- **Watching** (PPO · multiplayer, 3-4 players): how much of its attention goes
  to each rival.
- **Over the game**: that estimate after every agent move. Hover for values,
  click a point (or an agent line in the move log) to see that decision again.
  Hollow points are captures.
- On the board, faint rings mark the squares the agent is considering, sized by
  how much it prefers each one.

## Are the dice fair?

Yes. Every die, yours and the agents', comes from one function (`fairDie` in
`js/ludo.js`): the browser's cryptographic generator with rejection sampling, so
each face is exactly 1/6. The agents only receive the board and the dice already
rolled; their only output is which move to make.

| | Dice | Sixes | Average |
|---|---|---|---|
| The die alone | 600,000 | 16.6% | 3.500 |
| PPO · 2 players, over 400 games vs the heuristic bot | 35,234 | 16.6% | 3.485 |
| Its opponent in those games | 34,026 | 17.0% | 3.504 |

No difference between the sides (chi-square 3.65 on 5 degrees of freedom; 11.07
would be significant).

## How it is built

| File | Contents |
|---|---|
| `js/ludo.js` | Rules for 2-4 players, board encoding, exact move results, network forward pass, agents |
| `js/app.js` | Board drawing, turn flow, agent panel and chart |
| `models/*.js` | Network weights (base64 float32), exported from the PyTorch checkpoints |
| `data/data.js` | Board geometry and the agent list |
| `fonts/` | Instrument Sans and IBM Plex Mono, bundled for offline use (OFL) |

## Tests

```bash
node tests/parity.test.js   # JS engine and network match the Python code (2 players)
node tests/multi.test.js    # 3 and 4 players: engine and both networks match the Python code
node tests/games.test.js    # full games for every agent, 2-4 players: legal moves, timing
node tests/dice.test.js     # the die is uniform and both sides get the same dice
node tests/board.test.js    # drawing paths trace the board: no jumps, home lanes clean
```

The parity tests replay recorded games move by move with the same dice and
compare network outputs with the Python implementation (worst difference about
2e-5).
