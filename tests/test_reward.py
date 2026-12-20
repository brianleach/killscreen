from killscreen.game import RewardSpec
from killscreen.reward import compute_reward

SPEC = RewardSpec(
    score_scale=0.01,
    dot_eaten=1.0,
    ghost_eaten=2.0,
    death_penalty=-5.0,
    level_clear_bonus=10.0,
    time_penalty=-0.001,
)


def _state(**kw):
    base = {
        "score": 0,
        "dots_remaining": 100,
        "ghosts_eaten": 0,
        "lives": 3,
        "level": 1,
    }
    base.update(kw)
    return base


def test_score_delta():
    r = compute_reward(_state(score=100), _state(score=110), SPEC)
    assert r == 0.1 - 0.001


def test_score_reset_credits_current_value():
    r = compute_reward(_state(score=999990), _state(score=10), RewardSpec(score_scale=1.0))
    assert r == 10.0


def test_dots_eaten_and_refill_ignored():
    r = compute_reward(_state(dots_remaining=100), _state(dots_remaining=97), SPEC)
    assert r == 3.0 - 0.001
    r = compute_reward(_state(dots_remaining=2), _state(dots_remaining=244), SPEC)
    assert r == -0.001


def test_ghost_eaten():
    r = compute_reward(_state(ghosts_eaten=0), _state(ghosts_eaten=2), SPEC)
    assert r == 4.0 - 0.001


def test_death_penalty():
    r = compute_reward(_state(lives=3), _state(lives=2), SPEC)
    assert r == -5.0 - 0.001


def test_level_clear_bonus():
    r = compute_reward(_state(level=1), _state(level=2), SPEC)
    assert r == 10.0 - 0.001


def test_time_penalty_scales_with_steps():
    r = compute_reward(_state(), _state(), RewardSpec(time_penalty=-0.5), steps=4)
    assert r == -2.0


def test_missing_fields_are_ignored():
    r = compute_reward({}, {}, SPEC)
    assert r == -0.001


def test_potential_shaping_rewards_height_progress():
    spec = RewardSpec(potential_field="mario_y", potential_scale=-1.0)
    # Climbing up: Y decreases by 20 -> +20 reward.
    assert compute_reward({"mario_y": 240}, {"mario_y": 220}, spec) == 20.0
    # Falling back down loses the same progress.
    assert compute_reward({"mario_y": 220}, {"mario_y": 240}, spec) == -20.0
    # A jump up and back down cancels out.
    up = compute_reward({"mario_y": 240}, {"mario_y": 227}, spec)
    down = compute_reward({"mario_y": 227}, {"mario_y": 240}, spec)
    assert up + down == 0.0
    # Zero scale leaves reward unshaped.
    assert compute_reward({"mario_y": 240}, {"mario_y": 220}, RewardSpec()) == 0.0


def test_dot_distance_pays_for_approach_only():
    spec = RewardSpec(dot_distance_scale=0.5)

    def reward(before, after, dots_after=100):
        return compute_reward(
            _state(dot_distance=before), _state(dot_distance=after, dots_remaining=dots_after), spec
        )

    assert reward(5, 4) == 0.5
    assert reward(4, 5) == -0.5
    assert reward(1, 2, dots_after=99) == 0.0  # ate a dot: the target moved
    assert reward(3, 20) == 0.0  # respawned
    assert reward(20, 3) == 0.0
    assert compute_reward(_state(), _state(dot_distance=4), spec) == 0.0
