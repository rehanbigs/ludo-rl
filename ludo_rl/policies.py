"""Policies share one interface: ``get_action(state, action_space) -> action | None``.

``make_policy(spec)`` builds one from a short string:

* ``random``                 uniform over legal moves
* ``heuristic``              hand-written rule scorer (baseline used in training)
* ``milestone2``             the course's compiled reference bot (third_party/, not in git)
* ``path/to/model.pt``       a trained PPO checkpoint (see ludo_rl.checkpoint)
* ``search:path/to/model.pt`` an afterstate checkpoint played with expectimax search
"""

from __future__ import annotations

import copy
import importlib
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

from ludo_rl import checkpoint
from ludo_rl.features import get_encoder
from ludo_rl.game import DESTINATION, SAFE_SQUARES
from ludo_rl.normalization import RunningMeanStd

REPO_ROOT = Path(__file__).resolve().parent.parent


class RandomPolicy:
    name = "random"

    def get_action(self, state, action_space):
        return random.choice(action_space) if action_space else None


class HeuristicPolicy:
    """Greedy one-ply scorer: finish > capture > unlock > reach safety > advance."""

    name = "heuristic"

    def get_action(self, state, action_space):
        if not action_space:
            return None
        gotis_0, gotis_1, roll, _, player_turn = state
        dice = roll[0] if roll else 0
        mine, theirs = (gotis_0.gotis, gotis_1.gotis) if player_turn == 0 else (gotis_1.gotis, gotis_0.gotis)

        opp_locs = [
            (g.position + 26 if g.position <= 24 else g.position - 26)
            for g in theirs
            if g.position != -1 and g.position <= 50
        ]

        best_score, best_action = -99999.0, action_space[0]
        for action in action_space:
            current = mine[action[1]].position
            score = 0.0
            if current == -1:
                score += 60
            else:
                target = current + dice
                if target == DESTINATION:
                    score += 200
                if target in opp_locs and target not in SAFE_SQUARES:
                    score += 150
                if target in SAFE_SQUARES and current not in SAFE_SQUARES:
                    score += 50
                score += target * 0.5
                if current in SAFE_SQUARES and target not in SAFE_SQUARES:
                    score -= 30
                if any(0 < (target - op) <= 6 for op in opp_locs):
                    score -= 20
            score += random.uniform(0, 2)  # tie-break
            if score > best_score:
                best_score, best_action = score, action
        return best_action


class PPOPolicy:
    """Plays a trained actor-critic checkpoint.

    ``norm``: ``"auto"`` uses the checkpoint's frozen statistics when present;
    ``"online"`` re-estimates them during play (how the original notebook
    evaluated models whose statistics were never saved); ``"none"`` disables it.
    """

    def __init__(self, path, greedy: bool = False, device: str = "cpu", norm: str = "auto"):
        self.path = str(path)
        self.name = Path(path).stem + (" (greedy)" if greedy else "")
        self.device = torch.device(device)
        self.model, self.features, self.obs_norm, self.meta = checkpoint.load(path, self.device)
        self._setup(greedy, norm)

    @classmethod
    def from_model(cls, model, features: str, obs_norm=None, greedy: bool = False, name: str = "agent"):
        """Wrap an in-memory model (a CPU copy is taken, so training can continue)."""
        self = cls.__new__(cls)
        self.path, self.name, self.device, self.meta = None, name, torch.device("cpu"), {}
        self.model = copy.deepcopy(model).cpu().eval()
        self.features = features
        self.obs_norm = None
        if obs_norm is not None:
            self.obs_norm = RunningMeanStd(obs_norm.mean.shape[0])
            self.obs_norm.load_state_dict(obs_norm.state_dict())
        self._setup(greedy, "auto")
        return self

    def _setup(self, greedy: bool, norm: str) -> None:
        self.encode, self.dim = get_encoder(self.features)
        self.greedy = greedy
        self.online = norm == "online"
        if self.online:
            self.obs_norm = RunningMeanStd(self.dim, self.device)
        elif norm == "none":
            self.obs_norm = None
        elif norm != "auto":
            raise ValueError(f"norm must be auto|online|none, not {norm!r}")

    def obs(self, state) -> torch.Tensor:
        x = torch.from_numpy(self.encode(state)).to(self.device).unsqueeze(0)
        if self.obs_norm is not None:
            x = self.obs_norm.normalize(x, update=self.online)
        return x

    @torch.no_grad()
    def get_action(self, state, action_space):
        if not action_space:
            return None
        mask = torch.ones(1, 4, device=self.device)
        for _, goti in action_space:
            mask[0, goti] = 0.0
        goti, _, _ = self.model.act(self.obs(state), mask, greedy=self.greedy)
        return pick_action(action_space, int(goti.item()))


def pick_action(action_space, goti_index: int):
    """Map a chosen piece to a concrete (dice, piece) move: first legal die wins."""
    for action in action_space:
        if action[1] == goti_index:
            return action
    return action_space[0]


def load_milestone2():
    """Import the course-provided ``milestone2`` extension.

    It is a compiled CPython 3.10 module (does not load on 3.12). Looked up in
    ``$LUDO_MILESTONE2_DIR`` and then ``third_party/``.
    """
    candidates = [os.environ.get("LUDO_MILESTONE2_DIR"), str(REPO_ROOT / "third_party")]
    for directory in filter(None, candidates):
        if any(Path(directory).glob("milestone2*")) and directory not in sys.path:
            sys.path.insert(0, directory)
    try:
        module = importlib.import_module("milestone2")
    except ImportError as exc:
        raise ImportError(
            "milestone2 not available: copy milestone2.so into third_party/ "
            "(or set LUDO_MILESTONE2_DIR) and use Python 3.10. "
            f"Original error: {exc}"
        ) from exc
    policy = module.Policy_Milestone2()
    policy.name = "milestone2"
    return policy


def make_policy(spec: str, greedy: bool = False, device: str = "cpu", norm: str = "auto"):
    key = spec.lower()
    if key == "random":
        return RandomPolicy()
    if key == "heuristic":
        return HeuristicPolicy()
    if key in ("milestone2", "m2"):
        return load_milestone2()
    if spec.startswith("search:"):
        from ludo_rl.search import ExpectimaxPolicy, ValuePolicy

        path = spec[len("search:"):]
        kind = torch.load(path, map_location="cpu", weights_only=False).get("kind")
        return ValuePolicy.load(path, search=True) if kind == "afterstate_value" else ExpectimaxPolicy.load(path)
    if Path(spec).exists():
        ckpt = torch.load(spec, map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict) and ckpt.get("kind") == "afterstate":
            from ludo_rl.afterstate import AfterstatePolicy

            return AfterstatePolicy.load(spec, greedy=greedy)
        if isinstance(ckpt, dict) and ckpt.get("kind") == "seated":
            from ludo_rl.multi import SeatedPolicy

            return SeatedPolicy.load(spec, greedy=greedy)
        if isinstance(ckpt, dict) and ckpt.get("kind") == "afterstate_value":
            from ludo_rl.search import ValuePolicy

            return ValuePolicy.load(spec)
        return PPOPolicy(spec, greedy=greedy, device=device, norm=norm)
    raise ValueError(f"unknown policy {spec!r}: use random|heuristic|milestone2|<checkpoint path>")


def seed_everything(seed: int | None) -> None:
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
