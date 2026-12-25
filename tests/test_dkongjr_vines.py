import os

import pytest

from killscreen.dkongjr_vines import (
    FLOORS,
    JUNGLE,
    Hang,
    Stand,
    Stretch,
    Terrain,
    Vine,
    died,
    in_play,
    vines_of,
)

# The jungle's table in RAM. Vine 0 holds the key.
VINES = ((107, 24, 48), (155, 24, 48), (19, 72, 224), (43, 72, 216), (67, 120, 168))
VINES += ((67, 168, 224), (107, 72, 200), (139, 72, 152), (163, 80, 200), (187, 80, 184))
VINES += ((211, 48, 144), (211, 144, 200), (235, 48, 144), (235, 144, 200))
KEY, V19, V43, V67_HIGH, V67_LOW, V107, V139 = 0, 2, 3, 4, 5, 6, 7
V163, V187, V211, V235 = 8, 9, 10, 12
WATER_SIDE, ISLAND_1, ISLAND_2, ISLAND_3, LOW_LEFT = 0, 1, 2, 3, 5

needs_roms = pytest.mark.skipif(
    not os.environ.get("KILLSCREEN_ROM_PATH"), reason="KILLSCREEN_ROM_PATH not set"
)


@pytest.fixture(scope="module")
def jungle():
    return Terrain(tuple(Vine(*vine) for vine in VINES), FLOORS[JUNGLE])


def moves(terrain, place):
    return {move.action: move.to for move in terrain.moves(place)}


def junior(x, y, **fields):
    flags = ("on_vine", "faces_right", "jumping", "falling")
    return {"junior_x": x, "junior_y": y} | {
        f"junior_{flag}": fields.get(flag, 0) for flag in flags
    }


def test_vines_of_leaves_out_the_unused_slots():
    state = {f"vine_{part}_{i}_{axis}": 0 for i in range(21) for part, axis in PARTS}
    state |= {"vine_pos_3_x": 43, "vine_y0_3_y": 72, "vine_y1_3_y": 216}
    assert vines_of(state) == (Vine(43, 72, 216),)


PARTS = (("pos", "x"), ("y0", "y"), ("y1", "y"))


@pytest.mark.parametrize(
    ("step", "alive", "wanted"), [(12, 1, True), (12, 0, False), (13, 1, False)]
)
def test_in_play(step, alive, wanted):
    assert in_play({"step": step, "junior_alive": alive}) is wanted


@pytest.mark.parametrize(
    ("before", "after", "wanted"),
    [
        ((12, 1), (12, 0), True),
        ((12, 1), (13, 1), True),  # out of time, or in the water
        ((12, 1), (12, 1), False),
        ((12, 1), (22, 0), False),  # the screen is cleared
        ((12, 0), (13, 0), False),  # told already
    ],
)
def test_died(before, after, wanted):
    states = [{"step": step, "junior_alive": alive} for step, alive in (before, after)]
    assert died(*states) is wanted


@pytest.mark.parametrize(
    ("state", "place"),
    [
        (junior(24, 232), Stand(WATER_SIDE, 24, -1)),
        (junior(24, 232, faces_right=1), Stand(WATER_SIDE, 24, 1)),
        (junior(43, 150, on_vine=1, faces_right=1), Hang(V43, 150, -1)),
        (junior(43, 150, on_vine=1), Hang(V43, 150, 1)),
        (junior(31, 150, on_vine=1), Stretch(V19, 150, 1)),  # one place, from either vine
        (junior(119, 150, on_vine=1), Stretch(V107, 150, 1)),  # an arm out over nothing
        (junior(24, 220, jumping=1), None),
        (junior(131, 216, falling=1), None),
        (junior(78, 232, on_vine=1), Stretch(V67_LOW, 229, 1)),
        (junior(85, 200, on_vine=1), None),
    ],
)
def test_place(jungle, state, place):
    assert jungle.place(state) == place


# Measured in MAME: the x a jump starts from, and what it ends on.
@pytest.mark.parametrize(
    ("floor", "side", "xs", "vine"),
    [
        (WATER_SIDE, 1, (22, 41), V43),
        (WATER_SIDE, 1, (42, 69), V67_LOW),
        (ISLAND_1, 1, (92, 105), V107),
        (ISLAND_3, 1, (184, 200), 11),
        (LOW_LEFT, 1, (75, 94), V107),
        (9, 1, (80, 105), KEY),
        (8, 1, (179, 198), V211),
    ],
)
def test_jumps_take_the_vines_they_took_in_the_game(jungle, floor, side, xs, vine):
    for x in xs:
        end, _ = jungle.jump(Stand(floor, x, side))
        assert (end.vine, end.side) == (vine, -side)


@pytest.mark.parametrize(
    ("floor", "x", "lands"), [(1, 112, 2), (1, 126, 2), (2, 150, 3), (2, 135, 2)]
)
def test_jumps_land_where_they_landed_in_the_game(jungle, floor, x, lands):
    end, frames = jungle.jump(Stand(floor, x, 1))
    assert end.floor == lands
    if x == 126:
        assert (end.x, frames) == (150, 49 + 4)


def test_no_jump_is_offered_that_could_end_in_the_water(jungle):
    assert jungle.jump(Stand(WATER_SIDE, 70, 1)) is None
    assert "jump_right" in moves(jungle, Stand(WATER_SIDE, 66, 1))
    # From here it is safe, but not from three pixels on, where a stuck action takes him.
    assert jungle.jump(Stand(WATER_SIDE, 67, 1)) is not None
    assert "jump_right" not in moves(jungle, Stand(WATER_SIDE, 67, 1))


def test_a_drop_of_24_pixels_kills(jungle):
    # Let go from 107 over the first island: he died from 192 and 194, not from 196.
    assert jungle.drop(119, 194, 1) is None
    assert jungle.drop(119, 196, 1)[0] == Stand(ISLAND_1, 119, 1)
    assert jungle.drop(79, 205, 1) is None  # water
    assert "right" not in moves(jungle, Stretch(V107, 194, 1))
    assert moves(jungle, Stretch(V107, 196, 1))["right"] == Stand(ISLAND_1, 119, 1)
    # The bottom of the vine at 187 is just too high over the third island.
    assert "down" not in moves(jungle, Hang(V187, 189, 1))


def test_floors_stop_him_on_a_vine(jungle):
    assert "up" not in moves(jungle, Hang(V163, 96, 1))
    assert "up" not in moves(jungle, Hang(V211, 96, 1))  # hangs just past the end of the floor
    assert moves(jungle, Hang(V235, 96, 1))["up"] == Hang(V235, 94, 1)
    assert "down" not in moves(jungle, Hang(V67_HIGH, 161, 1))
    assert jungle.next_vine(V187, 1, 139) == V211
    assert jungle.next_vine(V187, 1, 140) is None
    assert "up" not in moves(jungle, Stretch(V163, 97, 1))


def test_he_does_not_slide_off_a_vine_too_high_to_let_go(jungle):
    # A stuck action after the slide from 194 would take him off the end, into the water.
    assert "down" in moves(jungle, Hang(V163, 193, 1))
    assert "down" not in moves(jungle, Hang(V163, 194, 1))
    assert "down" in moves(jungle, Hang(V107, 202, 1))  # an island is just below


def test_two_vines_end_where_the_shorter_one_does(jungle):
    # 163 reaches down to 205 and 187 to 189.
    assert moves(jungle, Stretch(V163, 186, 1))["down"] == Stretch(V163, 189, 1)
    assert "down" not in moves(jungle, Stretch(V163, 187, 1))


def test_walking_to_a_deadly_end_costs_more(jungle):
    def cost(floor, x):
        return next(m.frames for m in jungle.moves(Stand(floor, x, 1)) if m.action == "right")

    assert cost(ISLAND_1, 129) > 100 + cost(ISLAND_1, 100)
    assert cost(9, 153) == cost(9, 130)  # a small step down


def test_the_way_to_the_key_goes_on_to_a_goal(jungle):
    goal = jungle.on_vine(KEY)
    left = jungle.frames_to(goal)
    place, frames = Stand(WATER_SIDE, 24, -1), 0.0
    while move := jungle.best(place, left):
        place, frames = move.to, frames + move.frames
    assert place in goal
    assert frames == pytest.approx(left[Stand(WATER_SIDE, 24, -1)])
    assert 900 < frames < 1100


def test_follow_waits_in_the_air_and_lets_the_jump_button_up(jungle):
    left = jungle.frames_to(jungle.on_vine(KEY))
    assert jungle.follow(junior(140, 200, jumping=1), left, "right") == "noop"
    ready = junior(30, 232, faces_right=1)
    assert jungle.follow(ready, left, "right") == "jump_right"
    assert jungle.follow(ready, left, "jump_right") == "noop"


@needs_roms
def test_the_way_plays_as_worked_out_with_no_enemies():
    from killscreen.env import KillscreenEnv

    env = KillscreenEnv("dkongjr", sticky_action_prob=0.0, start_delay_max_frames=0)
    try:
        env.reset(seed=0)
        assert vines_of(env.last_state) == tuple(Vine(*vine) for vine in VINES)
        terrain = Terrain(vines_of(env.last_state), FLOORS[JUNGLE])
        left = terrain.frames_to(terrain.on_vine(KEY))
        names = env.game.action_names()
        gone = {base + 0x20 * i: 0 for base, n in ((0x6400, 5), (0x6700, 10)) for i in range(n)}
        wanted, seen, last = terrain.place(env.last_state), [], "noop"
        frames = left[wanted]
        steps = 0
        while not env.last_state["junior_has_key"]:
            env._bridge.write(gone)
            last = terrain.follow(env.last_state, left, last)
            env.step(names.index(last))
            steps += 1
            assert steps < 400 and in_play(env.last_state)
            place = terrain.place(env.last_state)
            on = place and (type(place), getattr(place, "vine", getattr(place, "floor", None)))
            if on and on not in seen:
                seen.append(on)
    finally:
        env.close()
    vines = [at for kind, at in seen if kind is Hang]
    assert vines == [V43, V67_HIGH, V107, V163, V187, V211, KEY]
    assert [at for kind, at in seen if kind is Stand] == [0, LOW_LEFT, 1, 2, 3, 8, 9]
    # Each move starts on a step, and the wait on a vine is not in the frames.
    assert 0.8 * frames < 4 * steps < 1.2 * frames
