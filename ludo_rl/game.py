"""Two-player Ludo engine.

The rules here are the ones every model in ``models/`` was trained on, and the
ones the ``milestone2`` opponent expects. Changing them invalidates the trained
models, so treat this file as frozen unless you also retrain.

Board model (from each player's own point of view):

* ``-1``       piece is in the yard (needs a 6 to enter)
* ``0..50``    shared outer track (51 squares walked by this player)
* ``51..55``   private home column
* ``56``       finished

The two players start 26 squares apart, so square ``p`` for one player is
square ``p + 26`` (``p <= 24``) or ``p - 26`` (``p >= 26``) for the other.

State tuple returned by :meth:`Ludo.step` / :meth:`Ludo.reset`::

    (gotis_player0, gotis_player1, roll, terminated, player_turn)

``roll`` is the list of dice still to be used this turn. A 6 grants another
roll (up to three dice); three 6s in a row forfeit the turn (empty roll).
An action is ``(dice_index, goti_index)`` taken from :meth:`get_action_space`.
When a game ends, ``player_turn`` is the index of the winner.
"""

from __future__ import annotations

import copy
import random

STARTING = -1
DESTINATION = 56
HOME_COLUMN_START = 51
SAFE_SQUARES = (0, 8, 13, 21, 25, 26, 34, 39, 47, 51, 52, 53, 54, 55, 56)


class Ludo:
    def __init__(self, render_mode: str = "", video: bool = False, video_name: str = "Video"):
        self.all_gotis = [Gotis("red"), Gotis("yellow")]
        self.dice = Dice()
        self.terminated = False
        self.player_turn = 0
        self.roll = self.dice.roll()
        self.render_mode = render_mode
        self.build_video = video
        self.video_name = video_name
        # States are recorded only when rendering, because deep copies are slow.
        self.states: list = []

    def __repr__(self) -> str:
        gotis_repr = "\n\n".join(repr(g) for g in self.all_gotis)
        return (
            f"{gotis_repr}\n\n"
            f"Dice Roll: {self.roll}\n"
            f"Terminated: {self.terminated}\n"
            f"Player Turn: {self.player_turn}"
        )

    # ------------------------------------------------------------------ API
    def reset(self):
        self.__init__(self.render_mode, self.build_video, self.video_name)
        return self._get_state()

    def step(self, action=None):
        if self.terminated:
            return self._get_state()
        if self._no_action_possible(action):
            return self._change_turn()
        if not self._is_valid_input(action):
            return self._handle_invalid_action()
        return self._perform_move(action)

    def get_action_space(self) -> list[tuple[int, int]]:
        gotis = self.all_gotis[int(self.player_turn)].gotis
        return [
            (dice_index, goti_index)
            for dice_index, dice in enumerate(self.roll)
            for goti_index, goti in enumerate(gotis)
            if self._is_valid_move(goti, dice)
        ]

    def check_win(self, gotis: "Gotis") -> bool:
        return all(goti.position == DESTINATION for goti in gotis.gotis)

    def render(self):
        """Render the recorded game (needs ``render_mode="human"``)."""
        from ludo_rl import render

        frames = render.render_states(self.states)
        if self.build_video:
            render.save_video(frames, self.video_name + ".mp4")
        return frames

    # ------------------------------------------------------------ internals
    def _perform_move(self, action):
        dice_index, goti_number = action
        dice = self.roll.pop(dice_index)

        me = int(self.player_turn)
        self.all_gotis[me].move_goti(goti_number, dice)
        current_goti = self.all_gotis[me].gotis[goti_number]

        # Capturing an opponent grants an extra roll.
        if self.all_gotis[1 - me].kill_goti(current_goti.convert_into_opponent_position()):
            return self._get_extra_turn()

        if self.check_win(self.all_gotis[me]):
            return self._handle_win()

        # Bringing a piece home also grants an extra roll.
        if current_goti.position == DESTINATION:
            return self._get_extra_turn()

        if len(self.roll) >= 1:
            return self._get_state()

        return self._change_turn()

    def _no_action_possible(self, action) -> bool:
        return action is None and not self.get_action_space()

    @staticmethod
    def _is_valid_move(goti: "Goti", dice: int) -> bool:
        if goti.position == STARTING:
            return dice == 6
        return goti.position + dice <= DESTINATION

    def _is_valid_input(self, action) -> bool:
        return action in self.get_action_space()

    def _change_turn(self):
        self.player_turn = not self.player_turn
        self.roll = self.dice.roll()
        return self._get_state()

    def _handle_invalid_action(self):
        # An illegal move forfeits the game: the opponent is declared winner.
        self.terminated = True
        if self.render_mode == "human":
            self.render()
        self.player_turn = not self.player_turn
        return self._get_state()

    def _handle_win(self):
        self.terminated = True
        if self.render_mode == "human":
            self.render()
        return self._get_state()

    def _get_extra_turn(self):
        self.roll += self.dice.roll()
        return self._get_state()

    def _get_state(self):
        state = (self.all_gotis[0], self.all_gotis[1], self.roll, self.terminated, self.player_turn)
        if self.render_mode == "human":
            self.states.append(copy.deepcopy(state))
        return state


class Gotis:
    """The four pieces of one player."""

    def __init__(self, color: str):
        self.color = color.capitalize()
        self.gotis = [Goti() for _ in range(4)]

    def __repr__(self) -> str:
        positions = "\n".join(f" Goti {i + 1}: {g.position}" for i, g in enumerate(self.gotis))
        return f"{self.color} Gotis' Distance from starting point:\n{positions}"

    def move_goti(self, goti_number: int, dice: int) -> None:
        self.gotis[goti_number].move(dice)

    def kill_goti(self, position: int) -> bool:
        for goti in self.gotis:
            if goti.position == position and goti.kill_goti():
                return True
        return False


class Goti:
    """A single piece. ``position`` is measured from its owner's start square."""

    def __init__(self, position: int = STARTING):
        assert STARTING <= position <= DESTINATION
        self.position = position

    def __repr__(self) -> str:
        return f"Goti's Distance from starting point: {self.position}"

    def move(self, dice: int) -> None:
        if self.position == STARTING:
            if dice == 6:
                self.position = 0
            return
        if self.position + dice <= DESTINATION:
            self.position += dice

    def convert_into_opponent_position(self) -> int:
        """This piece's square in the opponent's frame, or -2 if it cannot be hit."""
        if STARTING >= self.position or self.position > 50 or self.position == 25:
            return -2
        if self.position <= 24:
            return self.position + 26
        return self.position - 26

    def kill_goti(self) -> bool:
        if self.position not in SAFE_SQUARES:
            self.position = STARTING
            return True
        return False


class Dice:
    def roll(self) -> list[int]:
        rolls: list[int] = []
        for _ in range(3):
            value = self.simulate_one_dice_roll()
            rolls.append(value)
            if value != 6:
                break
            if len(rolls) == 3:  # three sixes: turn is lost
                return []
        return rolls

    @staticmethod
    def simulate_one_dice_roll() -> int:
        return random.randint(1, 6)


def to_opponent_frame(position: int) -> int:
    """Map a square on the outer track to the other player's numbering."""
    return position + 26 if position <= 24 else position - 26
