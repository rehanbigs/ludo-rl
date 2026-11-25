import random

import pytest

from ludo_rl.game import DESTINATION, STARTING, Dice, Goti, Ludo, to_opponent_frame
from ludo_rl.policies import RandomPolicy
from ludo_rl.arena import play_game


def set_positions(env, p0, p1, roll, turn=0):
    for g, p in zip(env.all_gotis[0].gotis, p0):
        g.position = p
    for g, p in zip(env.all_gotis[1].gotis, p1):
        g.position = p
    env.roll = list(roll)
    env.player_turn = turn


def test_dice_rolls_stop_on_non_six_and_triple_six_forfeits(monkeypatch):
    seq = iter([6, 6, 3])
    monkeypatch.setattr(Dice, "simulate_one_dice_roll", staticmethod(lambda: next(seq)))
    assert Dice().roll() == [6, 6, 3]
    seq2 = iter([6, 6, 6])
    monkeypatch.setattr(Dice, "simulate_one_dice_roll", staticmethod(lambda: next(seq2)))
    assert Dice().roll() == []


def test_piece_needs_six_to_leave_yard():
    env = Ludo()
    set_positions(env, [STARTING] * 4, [STARTING] * 4, [5])
    assert env.get_action_space() == []
    env.roll = [6]
    assert env.get_action_space() == [(0, i) for i in range(4)]


def test_cannot_overshoot_destination():
    g = Goti(54)
    g.move(3)
    assert g.position == 54
    g.move(2)
    assert g.position == DESTINATION


def test_capture_sends_opponent_home_and_grants_extra_roll():
    env = Ludo()
    # player 0 piece at 3 moving 2 -> 5; opponent piece at 31 (= my 5) is not on a safe square
    set_positions(env, [3, -1, -1, -1], [31, -1, -1, -1], [2])
    state = env.step((0, 0))
    assert env.all_gotis[1].gotis[0].position == STARTING
    assert state[4] == 0  # capture grants another roll, so it is still player 0's turn


def test_safe_square_blocks_capture():
    env = Ludo()
    # target 8 is a safe square; opponent at 34 (= my 8)
    set_positions(env, [3, -1, -1, -1], [34, -1, -1, -1], [5])
    env.step((0, 0))
    assert env.all_gotis[1].gotis[0].position == 34


def test_win_and_illegal_move_forfeit():
    env = Ludo()
    set_positions(env, [56, 56, 56, 55], [-1] * 4, [1])
    state = env.step((0, 3))
    assert state[3] and state[4] == 0

    env = Ludo()
    set_positions(env, [-1] * 4, [-1] * 4, [6])
    state = env.step((5, 0))  # illegal: there is no die #5
    assert state[3] and state[4] == 1  # opponent declared winner


def test_frame_conversion_is_an_involution_on_the_shared_track():
    for p in range(0, 51):
        if p == 25:
            continue
        assert to_opponent_frame(to_opponent_frame(p)) == p


def test_random_games_terminate():
    random.seed(0)
    for _ in range(50):
        winner, steps = play_game(RandomPolicy(), RandomPolicy())
        assert winner in (0, 1) and steps > 0


@pytest.mark.parametrize("seed", [0, 1])
def test_seeded_games_are_reproducible(seed):
    random.seed(seed)
    a = play_game(RandomPolicy(), RandomPolicy())
    random.seed(seed)
    b = play_game(RandomPolicy(), RandomPolicy())
    assert a == b
