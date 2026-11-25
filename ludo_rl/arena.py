"""Head-to-head evaluation with seat swapping."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from tqdm import tqdm

from ludo_rl.game import Ludo


def play_game(policy_0, policy_1, env: Ludo | None = None, max_steps: int = 10_000):
    """Play one game; returns ``(winner_seat, n_steps)``."""
    env = env or Ludo()
    state = env.reset()
    policies = (policy_0, policy_1)
    for step in range(max_steps):
        if state[3]:
            return int(state[4]), step
        seat = int(state[4])
        state = env.step(policies[seat].get_action(state, env.get_action_space()))
    raise RuntimeError("game did not terminate")


def wilson_interval(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = wins / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half


@dataclass
class DuelResult:
    name_a: str
    name_b: str
    games: int = 0
    wins_a: int = 0
    wins_a_first: int = 0  # wins of A when seated first (player 0)
    games_a_first: int = 0
    total_steps: int = 0
    extra: dict = field(default_factory=dict)

    @property
    def win_rate(self) -> float:
        return self.wins_a / self.games if self.games else 0.0

    def summary(self) -> str:
        lo, hi = wilson_interval(self.wins_a, self.games)
        first = self.wins_a_first / max(self.games_a_first, 1)
        second = (self.wins_a - self.wins_a_first) / max(self.games - self.games_a_first, 1)
        return (
            f"{self.name_a} vs {self.name_b}: {self.wins_a}/{self.games} = {100 * self.win_rate:.1f}% "
            f"[95% CI {100 * lo:.1f}-{100 * hi:.1f}] | as P0 {100 * first:.1f}%, as P1 {100 * second:.1f}% "
            f"| avg {self.total_steps / max(self.games, 1):.0f} steps/game"
        )


def duel(policy_a, policy_b, n_games: int = 1000, progress: bool = True) -> DuelResult:
    """Play ``n_games`` (half with each seat order) and report A's results."""
    result = DuelResult(getattr(policy_a, "name", "A"), getattr(policy_b, "name", "B"))
    env = Ludo()
    for i in tqdm(range(n_games), disable=not progress, desc=f"{result.name_a} vs {result.name_b}", leave=False):
        a_first = i % 2 == 0
        winner, steps = play_game(policy_a, policy_b, env) if a_first else play_game(policy_b, policy_a, env)
        a_won = winner == (0 if a_first else 1)
        result.games += 1
        result.total_steps += steps
        result.wins_a += a_won
        if a_first:
            result.games_a_first += 1
            result.wins_a_first += a_won
    return result
