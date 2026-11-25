"""Encoders and reward must match the original notebook code bit-for-bit.

``tests/data/golden.npz`` was produced by ``tests/make_golden.py`` from the
original ``state_utils.py`` (82-dim) and ``state_utils_worked.py`` (37-dim).
"""

from pathlib import Path

import numpy as np
import pytest

from ludo_rl.features import encode_v1, encode_v2, shaped_reward
from ludo_rl.game import Ludo

GOLDEN = Path(__file__).parent / "data" / "golden.npz"


def build_state(pos, roll, turn):
    env = Ludo()
    for g, p in zip(env.all_gotis[0].gotis + env.all_gotis[1].gotis, pos):
        g.position = int(p)
    return (env.all_gotis[0], env.all_gotis[1], [int(r) for r in roll if r > 0], False, int(turn))


@pytest.fixture(scope="module")
def golden():
    if not GOLDEN.exists():
        pytest.skip("golden fixture missing")
    return np.load(GOLDEN)


def test_v1_matches_original(golden):
    for pos, roll, turn, expected in zip(golden["pos"], golden["roll"], golden["turn"], golden["v1"]):
        got = encode_v1(build_state(pos, roll, turn))
        assert got.shape == (37,)
        np.testing.assert_array_equal(got, expected)


def test_v2_matches_original(golden):
    for pos, roll, turn, expected in zip(golden["pos"], golden["roll"], golden["turn"], golden["v2"]):
        got = encode_v2(build_state(pos, roll, turn))
        assert got.shape == (82,)
        np.testing.assert_array_equal(got, expected)


def test_reward_matches_original(golden):
    for args, expected in zip(golden["rew_in"], golden["rew"]):
        a = [int(x) for x in args]
        assert shaped_reward(a[0:4], a[4:8], a[8:12], a[12:16]) == pytest.approx(expected, abs=1e-12)


def test_encoders_are_seat_symmetric():
    """Swapping the seats and the turn must give the same observation."""
    s = build_state([5, 20, -1, 52, 30, -1, 8, 56], [4], 0)
    mirrored = (s[1], s[0], s[2], False, 1)
    for enc in (encode_v1, encode_v2):
        np.testing.assert_array_equal(enc(s), enc(mirrored))
