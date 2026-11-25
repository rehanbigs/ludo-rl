"""Actor-critic networks.

Parameter names (``actor_net.*`` / ``critic_net.*``) match the original
checkpoints so old ``.pth`` files load without renaming.

* ``mlp``       - Linear-Tanh-Linear-Tanh-Linear (the 37-dim ``ppo37`` models)
* ``mlp_ln``    - same with LayerNorm before each Tanh and orthogonal init
                  (the 82-dim ``ppo82`` models)
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

ACTION_DIM = 4  # the policy picks which of the 4 pieces to move


def _ortho(layer: nn.Linear, std: float = float(np.sqrt(2)), bias: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


def _mlp(in_dim: int, out_dim: int, hidden: tuple[int, int], layernorm: bool, out_std: float) -> nn.Sequential:
    h1, h2 = hidden
    if layernorm:
        return nn.Sequential(
            _ortho(nn.Linear(in_dim, h1)), nn.LayerNorm(h1), nn.Tanh(),
            _ortho(nn.Linear(h1, h2)), nn.LayerNorm(h2), nn.Tanh(),
            _ortho(nn.Linear(h2, out_dim), std=out_std),
        )
    return nn.Sequential(
        nn.Linear(in_dim, h1), nn.Tanh(),
        nn.Linear(h1, h2), nn.Tanh(),
        nn.Linear(h2, out_dim),
    )


ARCHS = {"mlp": False, "mlp_ln": True}


class ActorCritic(nn.Module):
    def __init__(self, state_dim: int, arch: str = "mlp_ln", hidden: tuple[int, int] = (512, 256),
                 action_dim: int = ACTION_DIM):
        super().__init__()
        if arch not in ARCHS:
            raise ValueError(f"unknown arch {arch!r}; choose from {sorted(ARCHS)}")
        ln = ARCHS[arch]
        self.arch = arch
        self.state_dim = state_dim
        self.actor_net = _mlp(state_dim, action_dim, hidden, ln, out_std=0.01)
        self.critic_net = _mlp(state_dim, 1, hidden, ln, out_std=1.0)

    @staticmethod
    def _masked_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # mask: 1 = illegal, 0 = legal (the convention used by every checkpoint)
        return logits.masked_fill(mask.bool(), -1e9)

    def act(self, state: torch.Tensor, mask: torch.Tensor, greedy: bool = False):
        value = self.critic_net(state)
        logits = self._masked_logits(self.actor_net(state), mask)
        dist = Categorical(logits=logits)
        action = logits.argmax(-1) if greedy else dist.sample()
        return action, dist.log_prob(action), value

    def evaluate(self, state: torch.Tensor, action: torch.Tensor, mask: torch.Tensor):
        value = self.critic_net(state)
        dist = Categorical(logits=self._masked_logits(self.actor_net(state), mask))
        return dist.log_prob(action), value, dist.entropy()
