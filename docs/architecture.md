# How the PPO agents work

This page explains the PPO agents in this repository: what each network
reads, what it outputs, how a move gets chosen, and how PPO trains it. Terms in
**bold** are defined where they first appear and again in the
[glossary](#glossary) at the end.

| Model | Network | Parameters | Plays | Training |
|---|---|---|---|---|
| `ppo_final` | afterstate actor-critic, 2 layers of 256 | 199,170 | 2 players | 425M decisions, about 2 hours |
| `ppo_512x3` | same design, 3 layers of 512 | 1,187,842 | 2 players | 390M decisions |
| `ppo_gpu_pilot` | same as `ppo_final` | 199,170 | 2 players | 128M decisions, 36 minutes |
| `ppo_multi` | seated actor-critic, starts from `ppo_final` | 465,926 | 2, 3 or 4 players | 30 minutes, then 608M decisions in 108 minutes |
| `ppo_full4` (experiment) | whole-table actor-critic, 2 layers of 512, from random weights | 783,362 | 4 players | 975M decisions in about 1 h 50 min |

```mermaid
flowchart LR
    NB["Notebook PPO<br/>ppo82_league<br/>picks a piece from 82 features"] -.->|"redesigned"| PI["ppo_gpu_pilot<br/>36 min"]
    PI -->|"same recipe, longer"| PF["ppo_final<br/>425M decisions"]
    PI -->|"same recipe, bigger network"| P5["ppo_512x3<br/>390M decisions"]
    PF -->|"weights copied in"| M1["ppo_multi, run 1<br/>30 min, 2-4 players"]
    M1 -->|"continued"| M2["ppo_multi, run 2<br/>108 min"]
    RW["Random weights"] -.->|"4 players only"| F4["ppo_full4<br/>experiment, 1 h 50 min"]
```

## The idea in one paragraph

An **agent** plays many games and adjusts a neural network so that moves which
led to wins become more likely. The network has two parts. The **actor** (the
**policy**) gives each legal move a probability. The **critic** (the **value
function**) estimates how good the current position is. During training the
critic is the yardstick: a move counts as good if the game went better than the
critic expected. **PPO** (Proximal Policy Optimization) is the rule for nudging
the actor towards such moves without changing it too much at once.

## What the network sees: 126 numbers

Every position is described from the point of view of the player to move.
Pieces are numbered by their distance from their owner's start: −1 in the
yard, 0–50 on the track, 51–55 in the home column, 56 finished. The opponent's
pieces are converted to my numbering of the shared track, so the network sees
where they actually stand relative to me.

### The raw position, before encoding

The game engine stores a position as three small integer vectors. B is the
number of games in the batch where the agent has to move now.

| Tensor | Shape | Type | Holds |
|---|---|---|---|
| `me` | [B, 4] | integer | My four pieces: −1 yard, 0–50 track, 51–55 home column, 56 finished, counted from my start |
| `opp` | [B, 4] | integer | The opponent's four pieces, in the same scale but counted from *their* start |
| `dice` | [B, 6] | integer | How many dice of each value 1–6 are still to be played this turn (a turn rolls up to three: 6, 6, then one more) |
| `mask` | [B, 24] | true/false | Which of the 24 moves are legal. Move slot = (die − 1) × 4 + piece, so slots 0–3 are "play a 1 with piece 0–3", ..., slots 20–23 are "play a 6" |

### The encoded position: a vector of 126 numbers

The network never sees those integers directly. They are turned into one
vector of 126 numbers, always from the point of view of the player to move.
Each place on the board gets its own slot, and every piece adds 0.5 to the
slot it stands on (two pieces on one square give 1.0). The opponent's track
squares are converted to my numbering of the shared track: their square p is
my square (p + 26) mod 52.

| Indices | Count | Holds | Value |
|---|---|---|---|
| 0 | 1 | My pieces in the yard | 0.5 per piece |
| 1–51 | 51 | My pieces on track squares 0–50 (index = square + 1) | 0.5 per piece |
| 52–56 | 5 | My pieces in my home column, steps 51–55 | 0.5 per piece |
| 57 | 1 | My finished pieces | 0.5 per piece |
| 58 | 1 | Opponent's pieces in their yard | 0.5 per piece |
| 59–110 | 52 | Opponent's pieces on the track, by square in **my** numbering (index = 59 + my square) | 0.5 per piece |
| 111–115 | 5 | Opponent's pieces in their home column, steps 51–55 | 0.5 per piece |
| 116 | 1 | Opponent's finished pieces | 0.5 per piece |
| 117–122 | 6 | Dice left to play, values 1 to 6 | 0.5 × count |
| 123 | 1 | Bonus roll: this position was reached by a move that earns another roll (a capture, or a piece reaching home) | 0 or 1 |
| 124 | 1 | My progress: Σ (position + 1) over my pieces ÷ 228 | 0 to 1 |
| 125 | 1 | Opponent's progress, the same | 0 to 1 |

228 = 4 × 57 is the total when all four pieces are home. Giving each place
its own slot lets the network learn what every square means (safe, dangerous,
close to home) without being told the rules.

### A worked example

Red to move. Red's pieces `me` = [−1, 1, 20, 52]: one in the yard, one on
square 1, one on square 20, one in the home column. Yellow's pieces `opp` =
[−1, −1, 30, 55]. Yellow's square 30 is red's square (30 + 26) mod 52 = 4,
and 55 is one step from home. Red rolled a 6 and a 3, so `dice` =
[0, 0, 1, 0, 0, 1].

The 126-vector has these non-zero entries (every other entry is 0):

| Index | Value | Why |
|---|---|---|
| 0 | 0.5 | one red piece in the yard |
| 2 | 0.5 | red piece on square 1 |
| 21 | 0.5 | red piece on square 20 |
| 53 | 0.5 | red piece on home step 52 |
| 58 | 1.0 | two yellow pieces in the yard |
| 63 | 0.5 | yellow piece on red's square 4 (59 + 4) |
| 115 | 0.5 | yellow piece on home step 55 |
| 119 | 0.5 | one 3 to play |
| 122 | 0.5 | one 6 to play |
| 124 | 0.3333 | red progress (0 + 2 + 21 + 53) ÷ 228 |
| 125 | 0.3816 | yellow progress (0 + 0 + 31 + 56) ÷ 228 |

The legal-move mask has 6 true slots: 9, 10, 11 (the 3 with pieces 1, 2, 3)
and 20, 21, 22 (the 6 with pieces 0, 1, 2). Piece 3 cannot play the 6
(52 + 6 overshoots 56), and piece 0 needs a 6 to leave the yard.

## `ppo_final`: the afterstate actor-critic

### What makes it different: it scores results, not moves

In Ludo the result of a move is known exactly before the next roll: which piece
lands where, and whether it captures. So instead of asking the network "which
of 24 action slots?", the agent **builds the board each legal move would lead
to** (the **afterstate**), and the actor scores those boards. The move whose
resulting board scores highest is the most likely choice.

A move is a pair (die value, piece): 6 values × 4 pieces = 24 slots. A **legal
move mask** marks which slots are possible right now, usually about 4. Illegal
slots get a score of −1,000,000,000, so their probability is zero.

In the diagram, B is the number of games where the agent moves now and L is the
total number of legal moves across those games (about 4 per game, so L ≈ 4B).

```mermaid
flowchart TB
    S["Raw position<br/>me [B,4], opp [B,4], dice [B,6]<br/>integers"]
    S --> M{"Legal move mask [B,24]<br/>slot = (die − 1) × 4 + piece"}
    M -->|"legal: L pairs (game b, slot c)"| R["apply_moves: exact rules<br/>move the piece, capture, use up the die<br/>→ me′ [L,4], opp′ [L,4], dice′ [L,6], bonus [L]"]
    M -->|"illegal slots"| X["logit −1e9<br/>probability 0"]
    R --> E["encode: one afterstate per legal move<br/>[L,126]"]
    subgraph ACTOR["Actor: one network, run on every afterstate"]
        direction TB
        A1["Linear 126 → 256 → [L,256]<br/>LayerNorm, SiLU"] --> A2["Linear 256 → 256 → [L,256]<br/>LayerNorm, SiLU"] --> A3["Linear 256 → 1 → [L]<br/>one score per legal move: a logit"]
    end
    E --> A1
    A3 --> SC["Scatter back into logits [B,24]"]
    X --> SC
    SC --> SM["Softmax over each row → π [B,24]<br/>probabilities, 0 on illegal slots"]
    SM --> ACT["Move [B]: sampled in training, argmax in play<br/>die = ⌊slot ÷ 4⌋ + 1, piece = slot mod 4"]
    S --> CE["encode the current position, bonus 0<br/>[B,126]"]
    subgraph CRITIC["Critic: separate weights, same shape"]
        direction TB
        C1["Linear 126 → 256 → [B,256]<br/>LayerNorm, SiLU"] --> C2["Linear 256 → 256 → [B,256]<br/>LayerNorm, SiLU"] --> C3["Linear 256 → 1 → [B]"]
    end
    CE --> C1
    C3 --> V["Value V(s) [B]<br/>expected result, about −1 to +1"]
```

| Step | Tensor | Shape | Holds |
|---|---|---|---|
| Input | `me`, `opp`, `dice` | [B,4], [B,4], [B,6] | The raw position (see above) |
| Input | `mask` | [B,24] | Legal move slots |
| Afterstates | `me′`, `opp′`, `dice′`, `bonus` | [L,4], [L,4], [L,6], [L] | The position after each legal move: the moved piece advanced, a captured opponent piece sent to the yard (−1), the die used up, bonus = 1 if the move earns another roll |
| Actor input | afterstate encodings | [L,126] | The 126-vector of each resulting position |
| Actor hidden layers | activations | [L,256], then [L,256] | Learned features of each resulting position |
| Actor output | logits | [L], scattered into [B,24] | One score per legal move; −1e9 on illegal slots |
| Policy | π | [B,24] | Probability of each move; each row adds up to 1 |
| Critic input | encoding of the current position | [B,126] | The 126-vector, with bonus = 0 |
| Critic output | V | [B] | Expected result of the game from here |

**Inputs:** the current position: my pieces, the opponent's pieces, the dice
left to play.

**Outputs:**
- **Actor:** one probability per legal move. In training the agent **samples**
  a move from these probabilities, which keeps it exploring. When playing for
  real it is **greedy**: it takes the most likely move.
- **Critic:** one number, the **value** V(s): the result it expects from this
  position, +1 for a sure win and −1 for a sure loss (plus the shaping term
  below). It is only needed for training. The web player turns it into the
  winning chance it shows: P(win) = (V + 0.5 × race lead + 1) / 2.

### The worked example, through `ppo_final`

The position from [the example above](#a-worked-example), run through the
trained `ppo_final`. Here B = 1 and L = 6, so the actor input is [6,126]:

| Slot | Move | Resulting position (`me′` / `opp′`) | Bonus | Logit | Probability |
|---|---|---|---|---|---|
| 9 | play the 3 with piece 1: square 1 → 4, **captures** yellow | [−1, 4, 20, 52] / [−1, −1, −1, 55] | 1 | 65.4 | **1.000** |
| 20 | play the 6 with piece 0: leave the yard | [0, 1, 20, 52] / unchanged | 0 | 37.6 | 0.000 |
| 10 | play the 3 with piece 2: 20 → 23 | [−1, 1, 23, 52] / unchanged | 0 | 26.5 | 0.000 |
| 11 | play the 3 with piece 3: home step 52 → 55 | [−1, 1, 20, 55] / unchanged | 0 | 18.0 | 0.000 |
| 22 | play the 6 with piece 2: 20 → 26 (a safe square) | [−1, 1, 26, 52] / unchanged | 0 | 16.5 | 0.000 |
| 21 | play the 6 with piece 1: 1 → 7 | [−1, 7, 20, 52] / unchanged | 0 | −10.1 | 0.000 |

The afterstate for slot 9 differs from the current position in exactly the
places the capture changed: index 5 (red piece now on square 4), index 58 =
1.5 (three yellow pieces in the yard), index 63 back to 0, index 119 back to 0
(the 3 is used), index 123 = 1 (the capture earns another roll), and
progress 0.3465 / 0.2456. The first hidden layer turns it into 256 numbers
(the first five are −0.167, 0.198, 0.125, −0.214, 0.989), the second into
256 more, and the last layer into the single logit 65.4.

The critic gives V = 0.621 for the position before the move. The race lead is
(76 − 87) ÷ 228 = −0.048, so the web player would show
P(win) = (0.621 + 0.5 × (−0.048) + 1) ÷ 2 ≈ 80%.

**Why afterstates help:**
- The network sees each move's consequences directly (a capture removes a
  piece from the board) instead of having to learn the rules.
- Two pieces on the same square give the same afterstate, hence the same score.
  The four pieces are treated alike for free.
- The agent picks which die to use as well as which piece. The notebook version
  always used the first die.

**Layers.** Each **Linear** layer multiplies its input by a learned weight
matrix and adds a bias. **LayerNorm** rescales each layer's outputs to a
steady range, which keeps training stable. **SiLU** (x · sigmoid(x)) is the
**activation function**: the bend that lets stacked layers learn more than a
straight line. Weights start **orthogonal**, a standard initialisation that
keeps signals from shrinking or exploding. The actor's last layer starts tiny
(scale 0.01), so at first every move is about equally likely.

| | Actor | Critic | Total |
|---|---|---|---|
| `ppo_final`, `ppo_gpu_pilot` (126 → 256 → 256 → 1) | 99,585 | 99,585 | 199,170 |
| `ppo_512x3` (126 → 512 → 512 → 512 → 1) | 593,921 | 593,921 | 1,187,842 |

`ppo_512x3` is six times larger and played equally well (50.9% head to head),
so the smaller `ppo_final` is the one to ship.

## How PPO trains it

### The loop

Training repeats one cycle about 950 times. Everything inside the box runs on
the GPU, with 16,384 games played side by side by a batched Ludo engine.

```mermaid
flowchart LR
    subgraph gpu["GPU"]
        direction LR
        E["16,384 games<br/>batched Ludo engine"] -->|"64 moves in every game"| B["Rollout buffer<br/>about 450,000 agent decisions:<br/>position, move, its probability,<br/>critic's value, reward"]
        B --> G["Advantages with GAE<br/>γ 0.999, λ 0.95"]
        G --> U["PPO update<br/>4 passes of 32,768-decision minibatches,<br/>Adam optimiser"]
        U -->|"new weights"| E
    end
    U -->|"every 10 updates"| P["Pool of the last 64<br/>past versions"]
    P -->|"opponents"| E
    U -->|"every 25 updates"| V["Evaluation<br/>16,384 games vs heuristic bot"]
    V -->|"if best so far"| C[("best.pt")]
```

1. **Rollout.** Every game advances 64 moves. Whenever it is the agent's turn,
   the buffer stores what it saw, the move it sampled, that move's
   probability, and the critic's value.
2. **Reward.** Each decision gets a reward when the agent's next decision comes
   (or the game ends). See below.
3. **Advantage.** For each decision: did things go better or worse than the
   critic expected? Computed with **GAE**.
4. **Update.** The actor and critic are trained on the buffer for up to 4
   **epochs** (passes), each split into **minibatches** of 32,768 decisions:
   about 56 gradient steps per cycle.
5. Repeat with the new weights.

**The rollout buffer.** T = 64 moves × N = 16,384 games. Every tensor has
one row per (move, game), and `valid` marks the rows where the agent, not its
opponent, was the one to move:

| Tensor | Shape | Holds |
|---|---|---|
| `me`, `opp` | [64, 16384, 4] | The raw position the agent saw |
| `dice` | [64, 16384, 6] | The dice it had left |
| `mask` | [64, 16384, 24] | Its legal moves |
| `act` | [64, 16384] | The move slot it sampled, 0–23 |
| `logp` | [64, 16384] | log π(move) when it played: the "old probability" PPO compares against |
| `val` | [64, 16384] | The critic's V(s) at that moment |
| `rew`, `done` | [64, 16384] | Reward credited to that decision, and whether the game ended after it |
| `valid`, `complete` | [64, 16384] | The agent moved here / its reward is known (its next decision or the game's end came within the 64 moves) |
| `adv`, `ret` | [64, 16384] | Computed afterwards: advantage, and return = advantage + value |

Of the 64 × 16,384 = 1,048,576 rows, about 446,000 are valid, complete agent
decisions. Those are flattened into one list of training examples and
shuffled. Each **minibatch** is 32,768 of them: `me`, `opp` [32768, 4],
`dice` [32768, 6], `mask` [32768, 24], `act`, `logp`, `adv`, `ret` [32768].
The network is run again on the minibatch, which gives new log-probabilities
of the stored moves [32768], new values [32768], and the entropy of each
policy [32768].

### The reward

```mermaid
flowchart LR
    D1["Agent's decision<br/>race lead Φ"] --> O["Opponent moves<br/>(and dice rolls)"] --> D2["Agent's next decision<br/>race lead Φ′"]
    D2 -->|"reward 0.5 × (0.999 Φ′ − Φ)"| D1
    D2 -.-> END["Game over<br/>reward +1 win or −1 loss"]
```

- **Outcome:** +1 for a win, −1 for a loss. Nothing else is rewarded directly:
  no points for captures or for leaving the yard. The agent works out for
  itself what leads to wins.
- **Shaping:** a small extra reward for gaining ground in the race. The race
  lead is Φ = (my squares travelled − theirs) / 228, and the shaping reward is
  0.5 × (γΦ′ − Φ). This form is **potential-based shaping**, which provably
  cannot change which strategy is best. It only gives a hint between the rare
  wins and losses, so learning starts faster.

### Advantages: γ, λ and GAE

- **γ (gamma) = 0.999**, the **discount factor**: a reward one decision later
  counts 0.999 as much. Close to 1, because the only real reward comes at the
  end of a long game.
- **TD error:** δ = r + γ V(s′) − V(s), the reward plus the critic's new
  estimate, minus its old one. Positive means "better than expected".
- **GAE** (Generalized Advantage Estimation) adds up future TD errors, each
  step weighted by (γλ). **λ (lambda) = 0.95** balances trusting the critic
  (low λ: low noise, but the critic's errors carry through) against using
  actual outcomes (high λ: unbiased, but noisy).
- The critic's target, the **return**, is advantage + value.

### The PPO update

For each minibatch, three losses are added up and minimised with **Adam**, an
optimiser that adapts its step size for every weight:

```mermaid
flowchart TB
    MB["Minibatch of 32,768 decisions"] --> N["Run the current network<br/>new probability of each stored move,<br/>new value, entropy"]
    N --> R["Ratio r = new probability / old probability"]
    R --> PG["Policy loss<br/>−min(r × A, clip(r, 0.8, 1.2) × A)"]
    N --> VL["Value loss<br/>0.5 × (V − return)², weight 0.5"]
    N --> EN["Entropy bonus<br/>weight 0.01 falling to 0.001"]
    PG & VL & EN --> L["Total loss"]
    L --> GR["Gradients, clipped to norm 1.0"] --> AD["Adam step<br/>learning rate 1e-3 falling to 1e-4"]
    AD --> NX["Next minibatch, until the pass is done"]
    NX --> K{"End of a pass:<br/>average KL above 0.03?"}
    K -->|"yes"| STOP["Stop this update early"]
    K -->|"no, and fewer than 4 passes"| NEXT["Another pass over the shuffled data"]
```

- **Policy loss with clipping.** A is the **advantage**, normalised within each
  minibatch. If A > 0 the move should become more likely. The ratio r measures
  how much it already has since the rollout. **Clipping** r to 0.8–1.2 stops
  the gain once a move's probability has changed by 20%, so one batch cannot
  push the policy too far. This is the "proximal" in PPO.
- **Value loss.** Trains the critic to predict the return.
- **Entropy bonus.** **Entropy** measures how spread out the move
  probabilities are. A small bonus for it keeps the agent trying alternatives
  early on, and fades as training goes on.
- **KL early stop.** **KL divergence** measures how far the new policy has
  moved from the one that played the rollout. Over 0.03 and the update stops,
  as a second guard against over-large steps.
- **Gradient clipping** caps the size of each step.
- **bf16 autocast:** the GPU computes in 16-bit numbers where that is safe,
  for speed.

### Opponents: a league

Each of the 16,384 games has a fixed opponent type, and the agent's seat (first
or second) is random in every game:

| Opponent | Share | Why |
|---|---|---|
| Itself (current weights) | 50% | **Self-play**: the opponent improves as the agent does |
| A past version, from a pool of the last 64 snapshots | 30% | Keeps it from forgetting how to beat older styles |
| Heuristic bot (hand-written rules) | 15% | A fixed, sensible opponent |
| Random legal moves | 5% | Punishes careless play |

The best checkpoint is chosen by win rate against the heuristic bot over
16,384 games every 25 updates. That many games makes the choice accurate to
about ±0.7 points instead of the ±10 of the notebook's 100-game checks.

### Settings, as used for `ppo_final`

| Setting | Value |
|---|---|
| Games in parallel × moves per rollout | 16,384 × 64 |
| Environment steps (moves by either side) | 1 billion, of which 425M were the agent's decisions |
| Learning rate | 1e-3, falling linearly to 1e-4 |
| Discount γ / GAE λ | 0.999 / 0.95 |
| PPO clip | 0.2 |
| Epochs × minibatch | 4 × 32,768, stopped early at KL 0.03 |
| Loss weights | value 0.5, entropy 0.01 → 0.001 |
| Gradient norm limit | 1.0 |
| Shaping weight | 0.5 |
| Time | about 2 hours on an RTX 5060 Ti, sharing it with two other runs |

`ppo_gpu_pilot` used the same settings for 36 minutes. `ppo_512x3` used a
learning rate of 5e-4.

## `ppo_multi`: one network for 2, 3 and 4 players

### The problem

`ppo_final` only knows "me against one opponent". With three opponents there
are twelve rival pieces, and some rivals matter more than others: one close to
winning is a bigger threat than one still in the yard. `ppo_multi` reads every
rival and learns how much each one counts.

### Reading the rivals

**The raw input.** B games where the agent moves now, each with N − 1 = K
rivals (K = 1, 2 or 3):

| Tensor | Shape | Holds |
|---|---|---|
| `me` | [B, 4] | My pieces, as for `ppo_final` |
| `rivals` | [B, K, 4] | Each rival's pieces, rivals in turn order (rival 1 moves right after me), converted to the 2-player frame (below) |
| `rivals` padded | [B, 3, 4] | Always 3 rivals: missing ones filled with −1 (all in the yard) |
| `present` | [B, 3] | true/false: which of the 3 rival slots are real players |
| `dice` | [B, 6] | Dice left to play |
| `mask` | [B, 24] | Legal move slots |

**The 2-player frame.** The shared layers come from `ppo_final`, which only
knows a single opponent who starts 26 squares from me. So a rival piece on my
square c (counted from my start) is stored as (c + 26) mod 52: where a
2-player opponent on that square would be in its own numbering. Pieces in the
yard (−1), in the home column (51–55) or finished (56) keep their value. One
square has no 2-player equivalent: my square 25, the one just before the
opposite colour's start, which a 2-player opponent never reaches. A rival
there is stored as 100 and gets its own input slot (index 84 below).

**One pair = 132 numbers.** For every afterstate, the network builds one
vector per rival, "me against rival k":

| Indices | Count | Holds |
|---|---|---|
| 0–125 | 126 | The 126-vector of [the 2-player encoding](#the-encoded-position-a-vector-of-126-numbers), with this rival as "the opponent". Index 84 (59 + 25) marks a rival on my square 25. |
| 126–128 | 3 | **Turn distance**, one-hot: 126 = this rival moves 1st after me, 127 = 2nd, 128 = 3rd |
| 129–131 | 3 | **Number of players**, one-hot: 129 = 2 players, 130 = 3, 131 = 4 |

The network reads each pair with the **same layers** (shared weights), then
combines the rivals. L is again the number of legal moves in the batch, and P
the number of real (game, rival) pairs among them.

```mermaid
flowchart TB
    S["Raw position<br/>me [B,4], rivals padded [B,3,4], present [B,3]<br/>dice [B,6], mask [B,24]"]
    S --> AM["apply_moves for each legal move<br/>me′ [L,4], rivals′ [L,3,4], dice′ [L,6], bonus [L]"]
    AM --> X["One pair per rival: x [L,3,132]<br/>126-vector + turn distance (3) + number of players (3)"]
    X --> SEL["Keep only real rivals: [P,132]"]
    subgraph TR["Shared trunk: the same weights for every rival"]
        direction TB
        T1["Linear 132 → 256 → [P,256]<br/>LayerNorm, SiLU"] --> T2["Linear 256 → 256 → [P,256]<br/>LayerNorm, SiLU"]
    end
    SEL --> T1
    T2 --> H["Put back per rival: h [L,3,256]<br/>zeros for missing rivals"]
    H --> OUT["Score head: Linear 256 → 1<br/>s [L,3], one score per rival"]
    H --> ATT["Attention head: Linear 256 → 1 → [L,3]<br/>missing rivals −1e9, softmax over rivals<br/>w [L,3], adds up to 1"]
    H --> MIX["Mixer: mean and max of h over real rivals<br/>[L,256] + [L,256] → [L,512]<br/>Linear 512 → 256, SiLU → [L,256], Linear 256 → 1 → [L]"]
    OUT & ATT --> POOL["Weighted sum Σ_k w_k s_k → [L]<br/>actor: × K, the number of rivals"]
    POOL & MIX --> SUM["Add → one logit per legal move [L]"]
    SUM --> LOG["Scatter into logits [B,24], illegal −1e9<br/>softmax → π [B,24]"]
```

| Step | Tensor | Shape | Holds |
|---|---|---|---|
| Pairs | x | [L, 3, 132] | One 132-vector per (legal move, rival slot) |
| Trunk input | x of real rivals | [P, 132] | Missing rivals are skipped, not computed |
| Trunk output | h | [L, 3, 256] | 256 learned features of "me against rival k" after this move |
| Per-rival score | s | [L, 3] | How good this move looks against each rival |
| Attention | w | [L, 3] | How much each rival counts, adding up to 1 over the real rivals |
| Mixer input | mean and max of h | [L, 512] | Summary of all rivals together |
| Actor output | logit | [L], then [B, 24] | K × Σ w s + mixer, per legal move |
| Policy | π | [B, 24] | Move probabilities |
| Critic input | x of the current position | [B, 3, 132] | The same pairs, bonus = 0 |
| Critic output | V, w | [B], [B, 3] | Expected result (Σ w s + mixer, no × K) and the attention shown as **Watching** |

The critic has the same structure with its own weights. The web player turns
its value into a winning chance for the table, P(win) = (E × (N − 1) + 1) / N
for N players, where E = V + 0.5 × race lead.

**Parts:**
- **Attention:** a learned weighting. The network scores how important each
  rival is from that rival's 256 numbers, and a softmax turns those scores
  into weights that add up to 1.
- **Mixer:** combines the rivals' summaries (their average and their maximum)
  to catch effects that come from the rivals together, not one at a time.
- **Weight sharing:** the trunk is one set of weights used for every rival, so
  the same network works with 1, 2 or 3 rivals.

| | Trunk | Score head | Attention head | Mixer | Per head | Actor + critic |
|---|---|---|---|---|---|---|
| Parameters | 100,864 | 257 | 257 | 131,585 | 232,963 | 465,926 |

### A 4-player worked example

The same red position as before (`me` = [−1, 1, 20, 52], a 6 and a 3 to play),
now with three rivals:

| Rival (turn order) | Pieces, own numbering | On red's squares | Stored as (2-player frame) |
|---|---|---|---|
| 1: green | [10, −1, −1, −1] | 23 | [49, −1, −1, −1] |
| 2: yellow | [30, 55, −1, −1] | 4, home column | [30, 55, −1, −1] |
| 3: blue | [40, 45, 48, 56] | 27, 32, 35, one finished | [1, 6, 9, 56] |

Blue is far ahead: one piece home and three close to it. Two moves capture
now: slot 9 (the 3 with piece 1, square 1 → 4) takes yellow's piece, and
slot 10 (the 3 with piece 2, square 20 → 23) takes green's.

For slot 9 the input is x [6, 3, 132] (6 legal moves, 3 rivals). Its three
pairs have the same "me" part (indices 0, 5, 21, 53 = 0.5; 122 = 0.5 for the
6 still to play; 123 = 1 for the bonus roll; 124 = 0.3465) and differ in the
rival part:

| Pair | Non-zero rival entries | Turn distance | Players |
|---|---|---|---|
| 1, green | 82 = 0.5 (red's square 23), 58 = 1.5 (three in the yard), 125 = 0.2193 | 126 = 1 | 131 = 1 |
| 2, yellow | 58 = 1.5 (the captured piece is back in the yard), 115 = 0.5 (home column), 125 = 0.2456 | 127 = 1 | 131 = 1 |
| 3, blue | 86, 91, 94 = 0.5 (squares 27, 32, 35), 116 = 0.5 (finished), 125 = 0.3333 | 128 = 1 | 131 = 1 |

What the trained `ppo_multi` outputs:

| Slot | Move | Probability | Attention (green / yellow / blue) |
|---|---|---|---|
| 10 | 20 → 23, captures green | **0.998** | 0.12 / 0.25 / 0.63 |
| 9 | 1 → 4, captures yellow | 0.002 | 0.22 / 0.20 / 0.58 |
| 11, 20, 21, 22 | the other four | 0.000 | about 0.17 / 0.25 / 0.58 |

The critic gives V = 0.129 for the position, with attention 0.12 / 0.23 /
0.65: most of it on blue, the real leader. The web player would show
P(win) = 33% (a fair share is 25%).

**A known approximation, visible in this example.** The progress numbers
(indices 124–125) and the race lead used for shaping and for the P(win)
estimate are computed in the 2-player frame. For a rival in a 3- or 4-player
game, index 125 measures where a 2-player opponent on those squares would be,
not how far the rival has really come. Blue's real progress is
(41 + 46 + 49 + 57) ÷ 228 = 0.85, but index 125 says 0.33. The squares
themselves are exact, and the finished and home-column pieces are visible.
With 4 players the turn distance tells the network where each rival started,
so it could learn the true distance. With 3 players it cannot: the gap between
seats depends on who is moving. Fixing this needs a corrected input and more
fine-tuning.

### Starting from `ppo_final` (warm start)

The trunk and score layers are copied from `ppo_final`. The new inputs (turn
distance, number of players) start at zero, the attention starts at "every
rival counts the same", and the mixer starts at zero. At that point:
- with 2 players it plays exactly like `ppo_final`;
- with 3 or 4 it plays like `ppo_final` with each opponent scored separately
  and the scores added.

Training then changes every weight. This is checked by `tests/test_multi.py`.

### How it is trained

The same PPO update as above, with these differences:

| | `ppo_final` | `ppo_multi` |
|---|---|---|
| Games in parallel | 16,384 two-player | 4,096 two-player + 6,144 three-player + 6,144 four-player |
| Reward | +1 win, −1 loss | +1 for the winner, −1/(N−1) for everyone else (adds up to zero, and 2 players still gives ±1) |
| Shaping | race lead over the opponent | race lead over the **leading** rival |
| Opponents | one opponent type per game | run 1: half the games pure self-play (every seat learns), the rest the learner in one seat against past versions, heuristic or random players. Run 2: every seat its own player (learner 60%, past version 20%, heuristic 15%, random 5%), at least one learner per table, and every learner seat trains |
| Advantages | per game | per game **and seat**, because several seats in one game may be learning |
| Learning rate | 1e-3 → 1e-4, linear | run 1: 3e-4 → 9e-5, linear. Run 2: 3e-4 constant, then falling to 3e-5 over the last 30% |
| Epochs | 4 | run 1: 4. Run 2: 2 (equally good per minute in 8-minute trials) |
| Best checkpoint | win rate vs heuristic bot | run 1: win rate vs heuristic bots. Run 2: average of win rate ÷ fair share, against heuristic bots (2, 3 and 4 players) and at tables of the run-1 model |
| Stopping | fixed budget | run 1: 30 minutes. Run 2: after 40 minutes without a new best (at least 60, at most 180) |

Its rollout buffer has the same layout as `ppo_final`'s, with the rivals in
place of `opp`: `riv` [64, 16384, 3, 4], `pres` [64, 16384, 3], plus `seat`
[64, 16384], the seat that moved, so advantages can be computed per seat.

Results and training curves are in [3 and 4 players](multiplayer.md).

## `ppo_full4`: a 4-player network that sees the whole table (experiment)

`ppo_multi` reads the board as separate "me against rival k" pairs, in the
2-player frame. This experiment asked whether a network that reads **every
piece of every player at once**, trained from random weights on 4-player games
only, would learn more multiplayer strategy and play better.

### The input: 246 numbers, true positions

Every square is in my numbering of the board, rivals in turn order (rival 1
moves right after me). With 4 players rival k starts 13k squares after me, so
each rival piece's true square and progress follow from the same board view
`ppo_multi` gets ([`ludo_rl/full4.py`](../ludo_rl/full4.py); checked against the
engine by `tests/test_full4.py`).

| Indices | Count | Holds |
|---|---|---|
| 0–57 | 58 | My pieces: yard, track squares 0–50, home column 51–55, finished (0.5 per piece) |
| 58–116 | 59 | Rival 1: yard, the 52 track squares in my numbering, their home column, finished |
| 117–175 | 59 | Rival 2, the same |
| 176–234 | 59 | Rival 3, the same |
| 235–240 | 6 | Dice left to play, 0.5 × count of each value |
| 241 | 1 | Bonus roll |
| 242 | 1 | My progress, Σ (position + 1) ÷ 228 |
| 243–245 | 3 | **True** progress of rivals 1, 2 and 3, the same scale |

### The network

The same afterstate design as `ppo_final`, wider: it scores the board each
legal move leads to. Unlike `ppo_multi` it has no per-rival pairs, attention or
mixer: one multilayer network sees all four players together, so it can
represent how the rivals affect each other.

```mermaid
flowchart TB
    S["Raw position<br/>me [B,4], rivals [B,3,4], dice [B,6], mask [B,24]"]
    S --> AM["apply_moves for each legal move<br/>me′ [L,4], rivals′ [L,3,4], dice′ [L,6], bonus [L]"]
    AM --> E["encode_full4: true squares and progress<br/>[L,246]"]
    subgraph ACTOR["Actor"]
        direction TB
        A1["Linear 246 → 512 → [L,512]<br/>LayerNorm, SiLU"] --> A2["Linear 512 → 512 → [L,512]<br/>LayerNorm, SiLU"] --> A3["Linear 512 → 1 → [L]"]
    end
    E --> A1
    A3 --> P["Scatter into logits [B,24], illegal −1e9<br/>softmax → π [B,24]"]
    S --> CE["encode_full4 of the current position<br/>[B,246]"]
    subgraph CRITIC["Critic: separate weights, same shape"]
        direction TB
        C1["Linear 246 → 512 → [B,512]<br/>LayerNorm, SiLU"] --> C2["Linear 512 → 512 → [B,512]<br/>LayerNorm, SiLU"] --> C3["Linear 512 → 1 → [B]"]
    end
    CE --> C1
    C3 --> V["Value V(s) [B]"]
```

| | Actor | Critic | Total |
|---|---|---|---|
| 246 → 512 → 512 → 1 | 391,681 | 391,681 | 783,362 |

### How it was trained

The same PPO update and trainer as `ppo_multi`
([`ludo_rl/train_multi.py`](../ludo_rl/train_multi.py) with `--arch full4
--init-from scratch`), with these settings:

| | |
|---|---|
| Games in parallel | 16,384, all with 4 players |
| Start | random weights |
| Reward | +1 for the winner, −1/3 for the others; shaping on the **true** race lead over the leading rival |
| Seats | learner 50%, past versions 20%, `ppo_multi` 15%, heuristic 10%, random 5% |
| Network size | 256×2 and 512×2 trained side by side for 23 minutes; 512×2 kept (39.5% against heuristic bots, against 37.7%) |
| Run 1 | learning rate 1e-3, entropy weight 0.01 falling; 530M decisions in 64 minutes, then stopped after 30 minutes without a new best |
| Run 2 | continued from run 1 for 45 minutes with the learning rate falling 1e-3 → 1e-4 and the entropy weight 0.006 → 0.001 from the start; 445M decisions |

```mermaid
flowchart LR
    R0["Random weights"] --> P2["256×2 and 512×2<br/>side by side, 23 min"]
    P2 -->|"512×2 kept"| R1["Run 1: constant learning rate<br/>64 min, plateaued"]
    R1 -->|"last weights"| R2["Run 2: learning rate falling<br/>45 min"]
    R2 --> B[("ppo_full4.pt")]
```

### Result

32,768 games per row (`scripts/compare_multi.py --players 4`):

| | `ppo_full4` | `ppo_multi` |
|---|---|---|
| vs 3 heuristic bots (fair share 25%) | 42.8% | 43.3% |
| vs 3 random players | 87.4% | 87.7% |
| `ppo_full4` at a table of 3 × `ppo_multi` | 24.5% (fair share 25%) | |
| Table of `ppo_full4` / `ppo_multi` / `ppo_final` / heuristic | 32.3% | 33.7% |

From random weights it reached `ppo_multi`'s level in under two hours, but not
beyond it. It did learn the multiplayer habit `ppo_multi` lacks: when it can
capture either the leading rival or another one, it takes the leader 68% of the
time, against 61% for `ppo_multi`, and it spares trailing rivals more often.
Measured with play-outs, that choice is worth about 0.8 points of winning chance
in the positions where it comes up, roughly once in ten games, so it does not
move the overall win rate. Two very different designs ending within half a
point of each other suggests 4-player Ludo is close to the ceiling for a policy
that picks each move without searching ahead. `ppo_multi` stays the 2-4 player
model of the web player.

## Glossary

| Term | Meaning |
|---|---|
| Activation function | The non-linear step after each layer (here SiLU) that lets a network learn curved relationships |
| Actor / policy | The part of the network that gives each legal move a probability |
| Adam | The optimiser: a gradient step with a separate, adaptive step size for every weight |
| Advantage (A) | How much better a decision turned out than the critic expected |
| Afterstate | The board right after a move, before the next dice roll |
| Attention | A learned weighting of several inputs (here, of the rivals) that adds up to 1 |
| Batch (B) | The games processed together in one call; every tensor's first dimension |
| bf16 autocast | Doing GPU arithmetic in 16-bit floating point where safe, for speed |
| Clipping (PPO) | Capping how much a move's probability can change from one batch (here 20%) |
| Critic / value function V(s) | The part of the network that estimates the expected result from a position |
| Discount factor (γ) | How much a reward one step later is worth compared with one now (0.999) |
| Entropy | How spread out the move probabilities are; a bonus for it encourages exploration |
| Epoch | One pass over the collected decisions during an update |
| Explained variance | How much of the variation in returns the critic predicts (1 is perfect); `ppo_final` ended at 0.66, high for a dice game |
| GAE (λ) | Generalized Advantage Estimation: a weighted sum of TD errors; λ trades noise against the critic's bias |
| Gradient clipping | Capping the size of each update step |
| Greedy / sampling | Taking the most likely move (playing for real) / drawing a move by its probability (training) |
| KL divergence | How different two policies are; used to stop an update that changed too much |
| LayerNorm | Rescaling a layer's outputs to mean 0 and spread 1 (then a learned scale), for stable training |
| League | Training against a mix of opponents: itself, past versions, fixed bots |
| Legal move mask | Marks which of the 24 move slots are possible; the others get probability 0 |
| Linear layer | Multiply by a learned weight matrix and add a learned bias |
| Logit | A raw score before softmax; higher means more likely |
| Minibatch | The slice of decisions used for one gradient step |
| One-hot | A group of slots where exactly one is 1, the rest 0 (e.g. turn distance: 1st, 2nd or 3rd) |
| Orthogonal initialisation | Starting weights as a rotation-like matrix, so signals keep their size through the layers |
| Potential-based shaping | An extra reward of the form γΦ′ − Φ; it speeds up learning and provably does not change the best strategy |
| PPO | Proximal Policy Optimization: policy-gradient training with clipped updates |
| Return | The (discounted) sum of rewards from a decision onward; the critic's training target |
| Rollout | Playing a batch of games with the current network to collect training data |
| Scatter | Writing a short list of values (one per legal move) back into their slots of a full [B, 24] table |
| Self-play | Playing against a copy of yourself |
| Shape [B, 24] | A tensor's size: here B rows (games) of 24 numbers (move slots) |
| SiLU | The activation x · sigmoid(x) |
| Softmax | Turns scores into probabilities that are positive and add up to 1 |
| TD error (δ) | r + γV(s′) − V(s): the surprise between the critic's estimate before and after one step |
| Warm start | Starting a new network from a trained one's weights instead of from random |

The code: [`ludo_rl/afterstate.py`](../ludo_rl/afterstate.py) (encoding,
afterstates, `ppo_final`'s network), [`ludo_rl/train_gpu.py`](../ludo_rl/train_gpu.py)
(2-player PPO), [`ludo_rl/multi.py`](../ludo_rl/multi.py) and
[`ludo_rl/train_multi.py`](../ludo_rl/train_multi.py) (`ppo_multi`).
