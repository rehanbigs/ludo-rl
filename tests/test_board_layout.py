"""The drawing coordinates must trace the board exactly (a wrong cell made pieces jump in and out of a home lane)."""

from ludo_rl import board_layout as layout

RED = layout.position_to_coordinate_mapping_red
YELLOW = layout.position_to_coordinate_mapping_yellow
HOME_COLUMNS = {(8, r) for r in range(10, 15)} | {(8, r) for r in range(2, 7)}


def test_paths_only_step_to_neighbouring_cells():
    for path in (RED, YELLOW):
        for i in range(1, 57):
            dx = abs(path[i][0] - path[i - 1][0])
            dy = abs(path[i][1] - path[i - 1][1])
            assert (dx + dy == 1) or (dx == 1 and dy == 1), f"jump at {i - 1}->{i}: {path[i - 1]} -> {path[i]}"


def test_track_never_enters_a_home_column_and_home_columns_are_where_drawn():
    for path, column in ((RED, [(8, r) for r in (14, 13, 12, 11, 10)]), (YELLOW, [(8, r) for r in (2, 3, 4, 5, 6)])):
        for p in range(51):
            assert tuple(path[p]) not in HOME_COLUMNS, f"track square {p} drawn in a home column: {path[p]}"
        assert [tuple(path[p]) for p in range(51, 56)] == column


def test_both_players_see_the_same_track_cells():
    for p in range(51):
        if p == 25:            # the square just before red's start: yellow's 51st is its home column instead
            continue
        q = p + 26 if p <= 24 else p - 26
        assert tuple(RED[q]) == tuple(YELLOW[p]), f"yellow {p} vs red {q}"
