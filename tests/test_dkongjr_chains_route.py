import pytest

from killscreen.dkongjr_chains_route import (
    BIRDS,
    CHAIN_X,
    CLIMB,
    CLIMB_ONE,
    FLOOR_Y,
    JAW_REACH,
    KEY_CHAIN,
    KEY_HOME,
    KEY_Y,
    LAST_PLACE,
    LOOK,
    LOOK_STEP,
    MOVES,
    SHIFT,
    SNAPJAWS,
    TOP_Y,
    bird_way,
    dodge,
    frames_left,
    grabs,
    guard,
    jaw_way,
    keys,
    met_after,
    next_move,
    next_stand,
    on_chains,
    place,
    plain_walk,
    slides_free,
    stand_cost,
    stands,
)
from killscreen.env import resolve_game

RIGHT = 0x80
HOME = 82


def state_at(x, y, home=(), *, vine=1, faces=0, jaws=(), birds=(), **more):
    """Junior at (x, y) with the keys of the chains in `home` in their locks. An enemy is its x,
    y and direction; the birds are given by slot."""
    birds = dict(birds)
    state = {
        "screen": 3,
        "level": 1,
        "difficulty": 2,
        "step": 12,
        "lives": 3,
        "junior_alive": 1,
        "junior_x": x,
        "junior_y": y,
        "junior_faces_right": faces,
        "junior_on_vine": vine,
        "junior_jumping": 0,
        "keys_left": 6 - len(home),
    }
    for i, chain in enumerate(KEY_CHAIN):
        state[f"block_{i}_y"] = HOME if chain in home else KEY_Y
    for i, fields in enumerate(SNAPJAWS):
        state |= zip(fields, (1, *jaws[i]) if i < len(jaws) else (0, 0, 0, 0), strict=True)
    for i, fields in enumerate(BIRDS):
        state |= zip(fields, (1, *birds[i]) if i in birds else (0, 0, 0, 0), strict=True)
    return state | more


def test_moves_are_the_games_actions():
    assert list(MOVES) == resolve_game("dkongjr").action_names()


def test_the_view_of_the_keys_goes_by_chain():
    state = state_at(48, 240, home=(0, 7), block_3_y=KEY_HOME, block_4_y=KEY_HOME - 1)
    assert keys(state) == (None, None, KEY_HOME, KEY_Y, None, KEY_Y, None, None)


@pytest.mark.parametrize(
    ("x", "faces", "at"),
    [(43, RIGHT, 0), (43, 0, 1), (55, 0, 2), (55, RIGHT, 2), (67, RIGHT, 3), (211, 0, LAST_PLACE)],
)
def test_places_go_up_by_one_from_hand_to_hand(x, faces, at):
    assert place(state_at(x, 200, faces=faces)) == at


@pytest.mark.parametrize(
    "change", [{"screen": 2}, {"step": 13}, {"junior_alive": 0}, {"keys_left": 0}]
)
def test_on_chains_needs_junior_in_play_with_keys_left(change):
    assert on_chains(state_at(48, 240))
    assert not on_chains(state_at(48, 240) | change)


def test_two_hands_push_the_two_keys_over_them_in_one_climb():
    # Both keys of a pair hang free at first, so the way is one climb.
    assert frames_left(state_at(103, KEY_Y, (0, 4, 5, 7))) == CLIMB * (KEY_Y - TOP_Y)
    # From the next place he shifts over first.
    beside = state_at(115, KEY_Y, (0, 4, 5, 7), faces=RIGHT)
    assert frames_left(beside) == SHIFT + CLIMB * (KEY_Y - TOP_Y)
    # He has to come from under a key that hangs lower than he does.
    above = state_at(103, 150, (0, 4, 5, 7), block_3_y=160, block_5_y=134)
    assert frames_left(above) > CLIMB * (160 - TOP_Y)
    assert frames_left(state_at(55, 100, range(8))) == 0


def test_one_hand_climbs_slower_and_pushes_one_key():
    state = state_at(91, KEY_Y, (0, 3, 4, 5, 7))
    assert stand_cost(state, 7) == CLIMB_ONE * (KEY_Y - TOP_Y)
    assert next_stand(state) == 8
    assert stand_cost(state_at(91, KEY_Y, (0, 4, 5, 7)), 7) > stand_cost(state, 7)


def test_a_snapjaw_that_climbs_ahead_holds_up_the_chains_it_is_on():
    free = state_at(103, KEY_Y, (0, 4, 5, 7))
    held_up = state_at(103, KEY_Y, (0, 4, 5, 7), jaws=[(91, 200, 8)])
    assert stand_cost(held_up, 8) == pytest.approx(3 * (200 - 64) / 0.625)
    # At a higher difficulty it climbs faster.
    assert stand_cost(held_up | {"difficulty": 5}, 8) < stand_cost(held_up, 8)
    # One that is below him, comes down or is on another chain does not.
    for jaw in ((91, 220, 8), (91, 200, 4), (67, 200, 8)):
        assert stand_cost(state_at(103, KEY_Y, (0, 4, 5, 7), jaws=[jaw]), 8) == frames_left(free)


def test_the_way_starts_with_the_keys_that_leave_least_to_do():
    # On and beside the last chain; the first chain has a place less, on its outer side.
    assert stands(keys(state_at(48, 240, (0, 2, 3, 4, 5)))) == [20, 21]
    assert stands(keys(state_at(48, 240, (2, 3, 4, 5, 7)))) == [1, 2]
    # The first chain is over him at the start of a life.
    assert next_stand(state_at(48, 240, vine=0)) == 2
    assert next_stand(state_at(55, 100, (0,))) == 8
    # Never the place between the pairs, which would leave a key on each side.
    assert next_stand(state_at(127, 230)) != 11


@pytest.mark.parametrize(
    ("x", "faces", "held"),
    [(78, 1, False), (79, 1, True), (94, 1, True), (95, 1, False)]
    + [(88, 0, False), (89, 0, True), (104, 0, True), (105, 0, False)],
)
def test_a_jump_takes_hold_within_reach_on_the_side_he_faces(x, faces, held):
    assert grabs(x, bool(faces), CHAIN_X.index(91)) == held


@pytest.mark.parametrize(
    ("state", "last", "move"),
    [
        (state_at(48, FLOOR_Y, vine=0), "noop", "jump"),
        (state_at(48, FLOOR_Y, vine=0), "jump", "noop"),
        (state_at(48, 230, vine=0, junior_jumping=1), "noop", "noop"),
        (state_at(24, FLOOR_Y, vine=0, faces=RIGHT), "noop", "right"),
        (state_at(90, FLOOR_Y, vine=0), "noop", "left"),
        (state_at(43, 237), "noop", "right"),
        (state_at(55, 237), "noop", "up"),
    ],
    ids=["jump", "button held", "in the air", "walk right", "walk left", "shift", "climb"],
)
def test_the_way_to_the_first_key(state, last, move):
    assert next_move(state, 2, last) == move


def test_he_slides_down_a_free_chain_before_he_moves_over():
    assert next_move(state_at(67, 100, (0,)), 8, "noop") == "down"
    assert next_move(state_at(67, KEY_Y, (0,)), 8, "noop") == "right"
    # With a hand on two chains he first lets go of the one whose key he would drag down.
    assert next_move(state_at(55, 150), 2, "noop") == "right"
    assert next_move(state_at(199, 150), 20, "noop") == "left"


def test_a_key_just_over_him_or_below_keeps_him_from_sliding():
    heights = (150, None, None, None, None, None, None, None)
    assert slides_free(heights, 1, 160)
    assert not slides_free(heights, 1, 159)
    assert not slides_free(heights, 1, 120)
    assert slides_free(heights, 3, 120)
    assert not slides_free(heights, 5, 120)  # two hands slide slowly


@pytest.mark.parametrize(
    ("x", "faces", "y", "move", "kept"),
    [
        (43, 0, 200, "left", "noop"),
        (43, RIGHT, 200, "jump_left", "noop"),
        (55, 0, 200, "left", "left"),
        (43, 0, 223, "left", "left"),
        (43, 0, 200, "right", "right"),
        (211, RIGHT, 200, "right", "noop"),
        (199, 0, 200, "right", "right"),
    ],
)
def test_the_guard_keeps_him_from_letting_go_at_a_deadly_height(x, faces, y, move, kept):
    assert guard(move, state_at(x, y, faces=faces)) == kept


def test_the_guard_leaves_a_junior_on_the_floor_alone():
    assert guard("left", state_at(43, 200, vine=0)) == "left"


def test_the_plain_way_plays_the_shortest_way():
    assert plain_walk(state_at(48, FLOOR_Y, vine=0), "noop") == "jump"
    assert plain_walk(state_at(55, 200, block_1_y=184), "noop") == "up"


@pytest.mark.parametrize(
    ("level", "slot", "corners"),
    [
        (1, 0, ((222, 66, 4, 54), (222, 120, 0))),
        (1, 1, ((222, 66, 4, 38), (222, 104, 0))),
        (1, 3, ((222, 66, 4, 46), (222, 112, 0))),
        (3, 3, ((222, 66, 4, 30), (222, 96, 0))),
        (1, 0, ((224, 171, 16, 45), (224, 216, 0))),
        (1, 1, ((224, 155, 16, 45), (224, 200, 0))),
        (3, 1, ((224, 171, 16, 66), (224, 237, 0))),
        (1, 3, ((222, 112, 0, 191), (31, 112, 8))),
        (1, 3, ((31, 112, 8, 51), (31, 163, 2))),
        (1, 3, ((31, 163, 2, 193), (224, 163, 16))),
    ],
)
def test_a_bird_turns_where_the_recorded_ones_did(level, slot, corners):
    (x, y, way, frames), (to_x, to_y, _) = corners
    state = state_at(55, 230, birds={slot: (x, y, way)}, level=level)
    at = bird_way(state, slot, frames)
    assert abs(at[0] - to_x) <= 1 and abs(at[1] - to_y) <= 1


def test_one_bird_turns_at_juniors_height():
    for y, turn in ((100, 100), (87, 120), (121, 120)):
        state = state_at(55, y, birds={4: (222, 66, 4)})
        assert bird_way(state, 4, 60)[1] == turn


def test_a_bird_leaves_the_screen_at_the_end_of_its_way():
    state = state_at(55, 230, birds={0: (20, 216, 0)})
    assert bird_way(state, 0, 10) == (10, 216)
    assert bird_way(state, 0, 12) == (0, 0)


def test_a_snapjaw_turns_at_the_end_of_a_chain_and_climbs_slower():
    state = state_at(55, 230, jaws=[(91, 219, 4), (91, 200, 8), (100, 64, 1), (100, 64, 2)])
    assert jaw_way(state, 0, 8) == (91, 224)
    assert jaw_way(state, 0, 32) == (91, 219)
    assert jaw_way(state, 1, 24) == (91, 195)
    assert jaw_way(state, 1, 5000) == (91, 64)
    assert jaw_way(state, 2, 8) == (105, 64)
    assert jaw_way(state, 3, 8) == (95, 64)
    for difficulty, x in ((1, 104), (3, 106), (4, 106), (5, 107), (6, 107)):
        assert jaw_way(state | {"difficulty": difficulty}, 2, 8) == (x, 64)


def met_by_one_that_stays(state, move, enemy_x, enemy_y):
    paths = [[(enemy_x, enemy_y, JAW_REACH)]] * (LOOK // LOOK_STEP)
    return met_after(state, move, 1, paths, 0)


def test_with_a_hand_on_two_chains_he_is_hit_from_both_sides():
    for enemy_x in (103 - 13, 103 + 13):
        assert met_by_one_that_stays(state_at(103, 200), "noop", enemy_x, 200) == 0
    left, right = state_at(91, 200, faces=RIGHT), state_at(91, 200)
    assert met_by_one_that_stays(left, "noop", 91 - 13, 200) == 0
    assert met_by_one_that_stays(left, "noop", 91 + 13, 200) == LOOK
    assert met_by_one_that_stays(right, "noop", 91 + 13, 200) == 0


def test_with_two_hands_he_climbs_to_an_enemy_sooner():
    assert met_by_one_that_stays(state_at(103, 200), "up", 103, 160) == 52
    assert met_by_one_that_stays(state_at(91, 200), "up", 91, 160) == LOOK


def test_a_side_press_may_turn_him_at_once():
    # Turned round, his body hangs where the enemy is.
    assert met_by_one_that_stays(state_at(91, 200, faces=RIGHT), "right", 103, 200) == LOOK_STEP


@pytest.mark.parametrize(
    ("state", "move"),
    [
        (state_at(103, 200), "up"),
        # On the chain he holds and coming down on him, on the next one, or beside his free side.
        (state_at(103, 200, jaws=[(91, 170, 4)]), "dodge"),
        (state_at(103, 200, jaws=[(139, 170, 4)]), "up"),
        (state_at(91, 200, jaws=[(115, 190, 8)]), "up"),
        # A bird crosses his way before he is past its row.
        (state_at(103, 195, birds={0: (70, 171, 2)}), "dodge"),
        (state_at(103, 195, birds={0: (130, 171, 2)}), "up"),
    ],
    ids=["free", "jaw above", "jaw elsewhere", "jaw beside", "bird comes", "bird gone"],
)
def test_he_climbs_on_only_where_no_enemy_will_be(state, move):
    assert (dodge("up", state) == "up") == (move == "up")


def test_he_leaves_a_chain_for_the_next_free_one():
    # Snapjaws close in from above and below; two places on he is clear of both.
    state = state_at(91, 150, jaws=[(91, 125, 4), (91, 170, 8)])
    assert dodge("up", state) == "right"
    # With the chain on the right taken too, he goes left, though he has to turn round first.
    state = state_at(91, 150, jaws=[(91, 105, 4), (91, 185, 8), (115, 150, 8)])
    assert dodge("up", state) == "left"


@pytest.mark.parametrize(("x", "faces", "away"), [(43, 0, "left"), (211, RIGHT, "right")])
def test_a_dodge_never_lets_go_of_the_outer_chains(x, faces, away):
    # They close in on his body, and round the chain he would be clear of them.
    beside = x + 13 if away == "left" else x - 13
    state = state_at(x, 150, faces=faces, jaws=[(beside, 130, 4), (beside, 170, 8)])
    assert dodge("noop", state) != away


def test_with_an_enemy_already_near_he_takes_what_keeps_him_unhurt_longest():
    assert dodge("up", state_at(91, 150, jaws=[(91, 139, 4)])) == "down"


def test_on_the_floor_he_does_not_dodge():
    assert dodge("right", state_at(91, 240, vine=0, jaws=[(120, 236, 2)])) == "right"
    assert LOOK > 2 * SHIFT


def test_the_plain_way_waits_for_a_bird():
    assert plain_walk(state_at(55, 195, block_1_y=179, birds={0: (20, 171, 2)}), "noop") != "up"
