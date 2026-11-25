"""Batched training environment: N games of agent vs. a mix of opponents.

Each sub-game advances until it is the agent's turn *and* the agent has a legal
move, so every observation handed to the learner is a real decision. Finished
games are reset immediately (the returned observation is then the first state
of the new game and ``done`` is True for that slot).
"""

from __future__ import annotations

import copy
import random

import numpy as np
import torch

from ludo_rl.features import WIN_REWARD, shaped_reward
from ludo_rl.game import Ludo
from ludo_rl.models import ActorCritic
from ludo_rl.normalization import RunningMeanStd
from ludo_rl.policies import pick_action


class SelfPlayOpponent:
    """Frozen snapshot(s) of the learner, run on CPU with the learner's normaliser."""

    name = "selfplay"

    def __init__(self, model: ActorCritic, encode, obs_norm: RunningMeanStd, pool_size: int = 20,
                 pool_prob: float = 0.2):
        self.model = copy.deepcopy(model).cpu().eval()
        self.encode = encode
        self.obs_norm = obs_norm
        self.pool: list[dict] = []
        self.pool_size = pool_size
        self.pool_prob = pool_prob

    def sync(self, state_dict: dict) -> None:
        sd = {k: v.detach().cpu().clone() for k, v in state_dict.items()}
        self.pool.append(sd)
        if len(self.pool) > self.pool_size:
            self.pool.pop(0)
        # Usually play the latest weights, sometimes an older snapshot.
        if self.pool_prob > 0 and len(self.pool) > 1 and random.random() < self.pool_prob:
            self.model.load_state_dict(random.choice(self.pool[:-1]))
        else:
            self.model.load_state_dict(sd)

    @torch.no_grad()
    def get_action(self, state, action_space):
        if not action_space:
            return None
        x = torch.from_numpy(self.encode(state)).unsqueeze(0)
        x = (x - self.obs_norm.mean.cpu()) / (self.obs_norm.var.cpu().sqrt() + 1e-8)
        mask = torch.ones(1, 4)
        for _, g in action_space:
            mask[0, g] = 0.0
        goti, _, _ = self.model.act(x, mask)
        return pick_action(action_space, int(goti.item()))


class LeagueEnv:
    def __init__(self, num_envs: int, encode, obs_norm: RunningMeanStd, device,
                 opponents: dict, weights: dict[str, float], random_seat: bool = False,
                 loss_penalty: float = 0.0):
        self.n = num_envs
        self.encode = encode
        self.obs_norm = obs_norm
        self.device = device
        self.opponents = opponents
        self.random_seat = random_seat
        self.loss_penalty = loss_penalty
        self.set_weights(weights)

        self.envs = [Ludo() for _ in range(num_envs)]
        self.seat = [0] * num_envs
        self.opp = [None] * num_envs
        self.prev = [None] * num_envs
        self.raw = [None] * num_envs

    def set_weights(self, weights: dict[str, float]) -> None:
        unknown = set(weights) - set(self.opponents)
        if unknown:
            raise ValueError(f"no opponent named {sorted(unknown)}")
        self.names = [k for k, w in weights.items() if w > 0]
        self.probs = np.array([weights[k] for k in self.names], dtype=np.float64)
        self.probs /= self.probs.sum()

    # ----------------------------------------------------------- helpers
    def _positions(self, i):
        env, s = self.envs[i], self.seat[i]
        return [g.position for g in env.all_gotis[s].gotis], [g.position for g in env.all_gotis[1 - s].gotis]

    def _advance(self, i, state):
        """Play opponent turns / forced passes until the agent must decide."""
        env, seat, opp = self.envs[i], self.seat[i], self.opp[i]
        while not state[3]:
            space = env.get_action_space()
            if int(state[4]) == seat:
                if space:
                    return state
                state = env.step(None)
            else:
                state = env.step(opp.get_action(state, space))
        return state

    def _reset_one(self, i):
        self.seat[i] = random.randint(0, 1) if self.random_seat else 0
        self.opp[i] = self.opponents[np.random.choice(self.names, p=self.probs)]
        state = self._advance(i, self.envs[i].reset())
        if state[3]:  # opponent won before we ever moved (practically impossible)
            return self._reset_one(i)
        self.prev[i] = self._positions(i)
        self.raw[i] = state
        return self.encode(state)

    def _obs(self, rows) -> torch.Tensor:
        x = torch.from_numpy(np.stack(rows)).to(self.device)
        return self.obs_norm.normalize(x, update=True)

    # --------------------------------------------------------------- API
    def reset(self) -> torch.Tensor:
        return self._obs([self._reset_one(i) for i in range(self.n)])

    def masks(self) -> torch.Tensor:
        m = torch.ones(self.n, 4)
        for i, env in enumerate(self.envs):
            for _, g in env.get_action_space():
                m[i, g] = 0.0
        return m.to(self.device)

    def step(self, actions: torch.Tensor):
        acts = actions.cpu().numpy()
        rows, rewards, dones, wins = [], np.zeros(self.n, np.float32), np.zeros(self.n, bool), np.zeros(self.n, bool)
        for i, env in enumerate(self.envs):
            space = env.get_action_space()
            state = env.step(pick_action(space, int(acts[i])))
            state = self._advance(i, state)

            cur = self._positions(i)
            reward = shaped_reward(self.prev[i][0], self.prev[i][1], cur[0], cur[1])
            self.prev[i] = cur

            if state[3]:
                won = int(state[4]) == self.seat[i]
                if not won:
                    reward -= self.loss_penalty
                rewards[i], dones[i], wins[i] = reward, True, won
                rows.append(self._reset_one(i))
            else:
                rewards[i] = reward
                rows.append(self.encode(state))
        info = {"wins": int(wins.sum()), "games": int(dones.sum())}
        return (self._obs(rows), torch.from_numpy(rewards).to(self.device),
                torch.from_numpy(dones.astype(np.float32)).to(self.device), info)


__all__ = ["LeagueEnv", "SelfPlayOpponent", "WIN_REWARD"]
