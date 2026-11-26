---
title: Ludo RL
colorFrom: red
colorTo: yellow
sdk: static
app_file: index.html
pinned: false
short_description: Play Ludo against reinforcement-learning agents
---

# Ludo RL in the browser

Play two-player Ludo against the agents trained in this repository, and see how
each one weighs its moves. Everything runs in the browser: the rules and the
neural networks are ported to JavaScript, and no server is needed.

## Play

Open `index.html` by double-clicking it. It works offline.

- Press **Roll** (or Space), then click one of your red pieces (or press 1–4).
  The number on each piece matches the log and the agent panel.
- When a roll gives you no legal move, the turn passes on after a second, as the
  rules require.
- Choose the opponent on the left. The percentage is its win rate against
  Milestone 2, the course's reference bot, over 2,000 games.

## Opponents

| Opponent | What it is | vs Milestone 2 |
|---|---|---|
| PPO final | Afterstate PPO policy, 425M decisions | 79.5% |
| TD(λ) + lookahead | Value network that averages over the next roll | 78.9% |
| PPO 512×3 | Larger network, same recipe | 77.1% |
| PPO pilot | 36 minutes of training | 76.8% |
| Heuristic bot | Hand-written rules | 51.1% |
| Random | Any legal move | 14.9% |

## What the agent panel shows

- **Move probabilities.** For PPO agents: the probability the policy gives each
  legal move, with the chosen one highlighted. Pieces on the same square make
  the same move, so they are listed together. For the TD agent: the winning
  chance it predicts after each move.
- **Its winning chance.** The agent's own estimate for the position. For PPO it
  comes from the critic; for TD it is the value of the chosen move.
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
node web/tests/games.test.js    # full games for every opponent: legal moves, timing
```

The parity test replays 40 recorded games move by move with the same dice, and
compares encodings, move results and network outputs on 150 positions with the
Python implementation (worst difference about 2e-5).

## Publishing as a Hugging Face Space

This folder is a complete static Space: the front matter at the top of this
file is the Space configuration. Create a Space with the Static SDK and push
the contents of `web/` to it.
