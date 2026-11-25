"""Render recorded games to frames / video with pygame (works headless).

    from ludo_rl.render import record_game, render_states, save_video
    states = record_game(policy_a, policy_b)
    save_video(render_states(states), "game.mp4")
"""

from __future__ import annotations

import copy
import os
from pathlib import Path

import numpy as np

from ludo_rl import board_layout as layout

ASSETS = Path(__file__).resolve().parent / "assets"
GRID_SIZE = 17
TILE_SIZE = 47
WINDOW_SIZE = GRID_SIZE * TILE_SIZE

_IMAGE_FILES = {
    "neutral_domain": "neutral_domain.png",
    "player_2_home": "player_2_home.png",
    "grey_1_home": "grey_home.png",
    "grey_2_home": "grey_home.png",
    "player_1_home": "player_1_home.png",
    "neutral_home": "neutral_home.png",
    "player_2_border": "player_2_border.png",
    "player_1_border": "player_1_border.png",
    "player_1_domain": "player_1_domain.png",
    "player_2_domain": "player_2_domain.png",
    "grey_domain": "grey_domain.png",
    "player_1_gotti": "player_1_gotti.png",
    "player_2_gotti": "player_2_gotti.png",
    **{f"dice_{i}": f"4_dice_{i}.png" for i in range(1, 7)},
}
_YARD_RED = [(3, 12), (4, 12), (3, 13), (4, 13)]
_YARD_YELLOW = [(12, 3), (13, 3), (12, 4), (13, 4)]
_DICE_SLOTS = [(329, 376), (376, 376), (423, 376), (470, 376), (517, 376), (564, 376), (611, 376)]


def _tiles(gotis, mapping, yard):
    return [yard[i] if g.position == -1 else mapping[g.position] for i, g in enumerate(gotis.gotis)]


class BoardRenderer:
    def __init__(self, headless: bool = True):
        if headless:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        os.environ.setdefault("SDL_AUDIODRIVER", "dummy")  # no sound needed; avoids ALSA errors in WSL
        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
        import pygame

        self.pygame = pygame
        pygame.display.init()
        self.screen = pygame.display.set_mode((WINDOW_SIZE, WINDOW_SIZE))
        pygame.display.set_caption("Ludo RL")
        self.images = {k: pygame.image.load(str(ASSETS / f)).convert() for k, f in _IMAGE_FILES.items()}

    def draw(self, state) -> np.ndarray:
        red, yellow, roll, _, turn = state
        grid = layout.grid_yellow_border if turn else layout.grid_red_border
        for pos, name in grid.items():
            self.screen.blit(self.images[name], pos)
        for value, slot in zip(roll[:7], _DICE_SLOTS):
            self.screen.blit(self.images[f"dice_{value}"], slot)
        # Player 0 (red) pieces use the player_2 sprite, as in the original renderer.
        for x, y in _tiles(red, layout.position_to_coordinate_mapping_red, _YARD_RED):
            self.screen.blit(self.images["player_2_gotti"], (x * TILE_SIZE, y * TILE_SIZE))
        for x, y in _tiles(yellow, layout.position_to_coordinate_mapping_yellow, _YARD_YELLOW):
            self.screen.blit(self.images["player_1_gotti"], (x * TILE_SIZE, y * TILE_SIZE))
        self.pygame.display.flip()
        return self.pygame.surfarray.array3d(self.screen).swapaxes(0, 1).copy()

    def close(self) -> None:
        self.pygame.quit()


def render_states(states, headless: bool = True) -> list[np.ndarray]:
    renderer = BoardRenderer(headless)
    try:
        return [renderer.draw(s) for s in states]
    finally:
        renderer.close()


def record_game(policy_0, policy_1, max_steps: int = 10_000) -> list:
    """Play one game and return deep copies of every state (for rendering)."""
    from ludo_rl.game import Ludo

    env = Ludo()
    state = env.reset()
    states = [copy.deepcopy(state)]
    policies = (policy_0, policy_1)
    for _ in range(max_steps):
        if state[3]:
            break
        state = env.step(policies[int(state[4])].get_action(state, env.get_action_space()))
        states.append(copy.deepcopy(state))
    return states


def save_video(frames, path, fps: float = 2) -> Path:
    """Write ``.mp4`` (needs imageio-ffmpeg) or ``.gif``."""
    import imageio

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".gif":
        imageio.mimsave(path, frames, duration=1000 / fps, loop=0)
    else:
        imageio.mimsave(path, frames, fps=fps)
    return path
