import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from killscreen.dkong_route import BarrelScreen  # noqa: E402
from killscreen.features import dkong_feature_count  # noqa: E402
from killscreen.ppo import (  # noqa: E402
    ActorCritic,
    PPOConfig,
    _space_from_meta,
    save_checkpoint,
)

spec = importlib.util.spec_from_file_location(
    "train_ppo", Path(__file__).resolve().parents[1] / "scripts" / "train_ppo.py"
)
train_ppo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_ppo)


def _checkpoint(path, values, obs_mode="dkong"):
    meta = {"game": "dkong", "obs_mode": obs_mode, "frame_skip": 4, "stack_frames": 4}
    meta |= {"obs_size": [84, 84], "downscale": "area", "obs_shape": [values], "n_actions": 8}
    model = ActorCritic(_space_from_meta(meta), 8)
    torch.nn.init.ones_(model.actor[1].bias)
    path.parent.mkdir(exist_ok=True)
    save_checkpoint(str(path), model, PPOConfig(), meta=meta)
    return model.state_dict()


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Runs main with training replaced, and returns what training was given."""
    for name in ("CHECKPOINT_DIR", "RUN_DIR", "REPORT_DIR"):
        monkeypatch.setattr(train_ppo, name, tmp_path / name)
    monkeypatch.setattr(train_ppo, "make_vector_env", lambda game, **kw: kw)

    def main(*argv):
        given = {}

        def train(env_fn, config, **kw):
            given.update(kw, env=env_fn(), config=config)

        monkeypatch.setattr(train_ppo, "train", train)
        monkeypatch.setattr("sys.argv", ["train_ppo.py", *argv])
        train_ppo.main()
        return given

    return main


DKONG = ("--game", "dkong", "--obs-mode", "dkong")


def test_barrel_screen_wraps_the_training_envs(run):
    assert run(*DKONG, "--barrel-screen")["env"]["wrapper"] is BarrelScreen
    assert run(*DKONG)["env"]["wrapper"] is None


def test_barrel_screen_is_refused_for_other_games(run):
    with pytest.raises(SystemExit, match="for Donkey Kong, not pacman"):
        run("--barrel-screen")


def test_clip_coef_reaches_the_learner(run):
    assert run("--clip-coef", "0.1")["config"].clip_coef == 0.1


def test_resume_logit_scale_multiplies_only_the_actors_last_layer(run, tmp_path):
    start = _checkpoint(tmp_path / "start.pt", dkong_feature_count())
    resume = (*DKONG, "--resume", str(tmp_path / "start.pt"))
    for argv, scale in ((resume, 1), ((*resume, "--resume-logit-scale", "2"), 2)):
        given = run(*argv)["init_state_dict"]
        for name, weights in start.items():
            last = name in ("actor.1.weight", "actor.1.bias")
            assert torch.equal(given[name], weights * scale if last else weights)


def test_a_checkpoint_of_an_older_dkong_view_cannot_be_resumed(run, tmp_path):
    _checkpoint(tmp_path / "old.pt", 160)
    with pytest.raises(SystemExit, match=r"obs_shape=\[160\], args give \[111\]"):
        run(*DKONG, "--resume", str(tmp_path / "old.pt"))


def test_a_champion_of_an_older_dkong_view_is_reported_before_training(run, tmp_path):
    champion = tmp_path / "CHECKPOINT_DIR" / "dkong_champion.pt"
    _checkpoint(champion, 160)
    with pytest.raises(SystemExit, match="older dkong view: move it away"):
        run(*DKONG)
    for values, obs_mode in ((dkong_feature_count(), "dkong"), (108, "maze")):
        _checkpoint(champion, values, obs_mode)
        assert run(*DKONG)
