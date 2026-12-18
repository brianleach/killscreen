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
