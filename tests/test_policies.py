import random

import pytest
import torch

from ludo_rl import checkpoint
from ludo_rl.arena import duel, play_game, wilson_interval
from ludo_rl.game import Ludo
from ludo_rl.models import ActorCritic
from ludo_rl.normalization import RunningMeanStd
from ludo_rl.policies import HeuristicPolicy, PPOPolicy, RandomPolicy, make_policy, load_milestone2


class LegalityChecker:
    """Wraps a policy and asserts every action it returns is legal."""

    def __init__(self, inner):
        self.inner, self.name = inner, getattr(inner, "name", "x")

    def get_action(self, state, space):
        a = self.inner.get_action(state, space)
        assert (a is None and not space) or a in space
        return a


@pytest.fixture
def tiny_checkpoints(tmp_path):
    paths = {}
    for features, dim, arch, norm in [("v1", 37, "mlp", False), ("v2", 82, "mlp_ln", True)]:
        model = ActorCritic(dim, arch=arch)
        rms = RunningMeanStd(dim) if norm else None
        p = tmp_path / f"{features}.pt"
        checkpoint.save(p, model, features, rms, {"test": True})
        paths[features] = p
    return paths


def test_heuristic_beats_random():
    random.seed(0)
    assert duel(HeuristicPolicy(), RandomPolicy(), 200, progress=False).win_rate > 0.7


def test_ppo_policies_play_legal_games(tiny_checkpoints):
    random.seed(0)
    torch.manual_seed(0)
    for path in tiny_checkpoints.values():
        for greedy in (False, True):
            me = LegalityChecker(PPOPolicy(path, greedy=greedy))
            for _ in range(5):
                play_game(me, LegalityChecker(RandomPolicy()))
                play_game(LegalityChecker(HeuristicPolicy()), me)


def test_checkpoint_roundtrip(tiny_checkpoints):
    model, features, norm, meta = checkpoint.load(tiny_checkpoints["v2"])
    assert features == "v2" and model.arch == "mlp_ln" and norm is not None and meta == {"test": True}
    _, _, norm1, _ = checkpoint.load(tiny_checkpoints["v1"])
    assert norm1 is None


def test_bare_state_dict_is_rejected(tmp_path):
    p = tmp_path / "bare.pth"
    torch.save(ActorCritic(37, arch="mlp").state_dict(), p)
    with pytest.raises(ValueError, match="convert_legacy"):
        checkpoint.load(p)


def test_make_policy_specs(tiny_checkpoints):
    assert make_policy("random").name == "random"
    assert make_policy("heuristic").name == "heuristic"
    assert isinstance(make_policy(str(tiny_checkpoints["v1"])), PPOPolicy)
    with pytest.raises(ValueError):
        make_policy("nope")


def test_wilson_interval():
    lo, hi = wilson_interval(50, 100)
    assert lo < 0.5 < hi and hi - lo < 0.2


def test_milestone2_if_available():
    try:
        m2 = load_milestone2()
    except ImportError:
        pytest.skip("milestone2 binary not installed")
    random.seed(0)
    env = Ludo()
    play_game(LegalityChecker(m2), LegalityChecker(RandomPolicy()), env)
