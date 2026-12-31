import importlib.util
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from killscreen.dkong_rivet_route import RivetScreen  # noqa: E402
from killscreen.dkong_rivet_view import rivet_feature_count  # noqa: E402
from killscreen.dkong_route import BarrelScreen, BarrelStarts  # noqa: E402
from killscreen.features import (  # noqa: E402
    barrel_feature_count,
    dkong_feature_count,
    dkong_wide_feature_count,
)
from killscreen.frogger_view import frogger_feature_count  # noqa: E402
from killscreen.pacman_lives import PacmanLives  # noqa: E402
from killscreen.pacman_start import PacmanStart  # noqa: E402
from killscreen.ppo import (  # noqa: E402
    ActorCritic,
    PPOConfig,
    _space_from_meta,
    join_checkpoints,
    load_checkpoint,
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

    def main(*argv, during=None):
        given = {}

        def train(env_fn, config, **kw):
            given.update(kw, env=env_fn(), config=config)
            if during:
                during(**kw)

        monkeypatch.setattr(train_ppo, "train", train)
        monkeypatch.setattr("sys.argv", ["train_ppo.py", *argv])
        train_ppo.main()
        return given

    return main


DKONG = ("--game", "dkong", "--obs-mode", "dkong")


def test_barrel_screen_wraps_the_training_envs(run):
    assert run(*DKONG, "--barrel-screen")["env"]["wrapper"] is BarrelScreen
    assert run(*DKONG)["env"]["wrapper"] is None


@pytest.fixture
def rivets(tmp_path):
    """The arguments of a rivet-screen run with two saved arrivals."""
    (tmp_path / "arrivals").mkdir()
    for seed in (2, 1):
        (tmp_path / "arrivals" / f"{seed}.sta").touch()
    _checkpoint(tmp_path / "barrels.pt", dkong_feature_count())
    argv = ["--game", "dkong", "--obs-mode", "rivets", "--barrel-net", str(tmp_path / "barrels.pt")]
    return [*argv, "--rivet-screen", str(tmp_path / "arrivals")]


def test_rivet_screen_wraps_the_training_envs(run, rivets, tmp_path):
    wrapper = run(*rivets, "--partly-cleared", "0.25")["env"]["wrapper"]
    assert wrapper.func is RivetScreen
    arrivals = [tmp_path / "arrivals" / name for name in ("1.sta", "2.sta")]
    given = {"arrivals": arrivals, "partly": 0.25, "start_prob": None}
    assert wrapper.keywords == given | {"starts": []}
    with pytest.raises(SystemExit, match="no .sta files"):
        run(*rivets, "--starts", str(tmp_path))
    starts = (*rivets, "--starts", str(tmp_path / "arrivals"))
    kw = run(*starts, "--start-prob", "0.5")["env"]["wrapper"].keywords
    assert (kw["starts"], kw["start_prob"]) == (arrivals, 0.5)
    with pytest.raises(SystemExit, match="needs --start-prob"):
        run(*starts)


@pytest.mark.parametrize("values", [214, 322])
def test_an_older_rivet_net_resumes_into_the_wider_view_with_the_same_play(
    run, rivets, tmp_path, values
):
    start = _checkpoint(tmp_path / "start.pt", values, "rivets")
    given = run(*rivets, "--resume", str(tmp_path / "start.pt"))["init_state_dict"]
    wide = rivet_feature_count()
    model = ActorCritic(_space_from_meta({"obs_mode": "rivets", "obs_shape": [wide]}), 8)
    model.load_state_dict(given)
    old = ActorCritic(_space_from_meta({"obs_mode": "rivets", "obs_shape": [values]}), 8)
    old.load_state_dict(start)
    seen = torch.randn(5, wide)
    torch.testing.assert_close(model.actor(seen), old.actor(seen[:, :values]))


def test_a_net_that_does_not_end_with_a_part_of_the_view_cannot_be_resumed(run, rivets, tmp_path):
    _checkpoint(tmp_path / "odd.pt", 215, "rivets")
    with pytest.raises(SystemExit, match=r"obs_shape=\[215\]"):
        run(*rivets, "--resume", str(tmp_path / "odd.pt"))


def test_rivet_screen_needs_its_view_its_arrivals_and_a_barrel_net(run, rivets, tmp_path):
    for left_out in ("--obs-mode", "--barrel-net", "--rivet-screen"):
        at = rivets.index(left_out)
        with pytest.raises(SystemExit, match="go together"):
            run(*rivets[:at], *rivets[at + 2 :])
    with pytest.raises(SystemExit, match="not both"):
        run(*rivets, "--barrel-screen")
    _checkpoint(tmp_path / "barrels.pt", 9, "rivets")
    with pytest.raises(SystemExit, match="plays from rivets, not a barrel view"):
        run(*rivets)
    (tmp_path / "none").mkdir()
    with pytest.raises(SystemExit, match="no saved arrivals"):
        run(*rivets, "--rivet-screen", str(tmp_path / "none"))


def test_the_champion_is_refused_as_the_barrel_net(run, rivets, tmp_path):
    champion = tmp_path / "CHECKPOINT_DIR" / "dkong_champion.pt"
    _checkpoint(champion, dkong_feature_count())
    with pytest.raises(SystemExit, match="which the gate may overwrite"):
        run(*rivets, "--barrel-net", str(champion))


@pytest.mark.parametrize("barrels", ["dkong", "dkong_wide"])
def test_the_gate_plays_a_rivet_net_joined_to_the_barrel_net(
    run, rivets, tmp_path, monkeypatch, barrels
):
    if barrels == "dkong_wide":
        _checkpoint(tmp_path / "barrels.pt", dkong_wide_feature_count(8), barrels)
    monkeypatch.setattr(train_ppo, "ROOT", tmp_path)
    played = []

    def evaluate(game, policy, seeds, **kw):
        played.append(kw["obs_mode"])
        metrics = ("highest_level", "screens_cleared", "score", "dots_eaten", "ghosts_eaten")
        return {f"mean_{name}": 1.0 for name in metrics}

    monkeypatch.setattr(train_ppo, "evaluate_policy", evaluate)
    meta = {"obs_mode": "rivets", "obs_shape": [rivet_feature_count()]}
    net = ActorCritic(_space_from_meta(meta), 8)

    def reach_a_checkpoint(on_checkpoint, **kw):
        on_checkpoint(500, net, PPOConfig())

    run(*rivets, "--run-name", "r", during=reach_a_checkpoint)
    assert played == [f"{barrels}+rivets"]
    folder = tmp_path / "CHECKPOINT_DIR"
    assert load_checkpoint(str(folder / "r" / "step_0000500.pt"))[1]["obs_mode"] == "rivets"
    champion, meta = load_checkpoint(str(folder / "dkong_champion.pt"))
    assert meta["obs_mode"] == f"{barrels}+rivets"
    for name, weights in net.state_dict().items():
        assert torch.equal(champion.nets["rivets"].state_dict()[name], weights)


def test_barrel_screen_is_refused_for_other_games(run):
    with pytest.raises(SystemExit, match="for Donkey Kong, not pacman"):
        run("--barrel-screen")


def test_qbert_is_trained_on_its_view_a_choice_for_each_hop(run, tmp_path):
    argv = ("--game", "qbert", "--obs-mode", "qbert")
    env = run(*argv)["env"]
    assert (env["obs_mode"], env["frame_skip"], env["until_ready"]) == ("qbert", 4, True)
    _checkpoint(tmp_path / "start.pt", 209, "qbert")
    with pytest.raises(SystemExit, match=r"until_ready=False, args give True"):
        run(*argv, "--resume", str(tmp_path / "start.pt"))


def test_frogger_is_trained_with_the_steps_of_its_view(run, tmp_path):
    argv = ("--game", "frogger", "--obs-mode", "frogger")
    env = run(*argv)["env"]
    assert (env["frame_skip"], env["until_ready"]) == (5, True)
    env = run(*DKONG)["env"]
    assert (env["frame_skip"], env["until_ready"]) == (4, False)
    assert run(*DKONG, "--frame-skip", "2")["env"]["frame_skip"] == 2
    _checkpoint(tmp_path / "start.pt", frogger_feature_count(), "frogger")
    with pytest.raises(SystemExit, match="frame_skip=4, args give 5"):
        run(*argv, "--resume", str(tmp_path / "start.pt"))
    with pytest.raises(SystemExit, match="until_ready=False, args give True"):
        run(*argv, "--frame-skip", "4", "--resume", str(tmp_path / "start.pt"))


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
    wide = dkong_wide_feature_count(8)
    for values, obs_mode in ((dkong_feature_count(), "dkong"), (wide, "dkong_wide"), (108, "maze")):
        _checkpoint(champion, values, obs_mode)
        assert run(*DKONG)
    _checkpoint(tmp_path / "rivets.pt", 9, "rivets")
    for values in (160, dkong_feature_count()):
        _checkpoint(tmp_path / "barrels.pt", values)
        nets = {"dkong": str(tmp_path / "barrels.pt"), "rivets": str(tmp_path / "rivets.pt")}
        join_checkpoints(nets, str(champion))
        if values == 160:
            with pytest.raises(SystemExit, match="older dkong view: move it away"):
                run(*DKONG)
        else:
            assert run(*DKONG)


@pytest.mark.parametrize(
    ("before", "now"),
    [("dkong", "dkong_wide"), ("dkong", "dkong_levels"), ("dkong_wide", "dkong_levels")],
)
def test_a_dkong_checkpoint_resumes_into_a_wider_view_with_the_same_play(
    run, tmp_path, before, now
):
    few, many = (barrel_feature_count(mode, 8) for mode in (before, now))
    start = _checkpoint(tmp_path / "start.pt", few, before)
    given = run("--game", "dkong", "--obs-mode", now, "--resume", str(tmp_path / "start.pt"))[
        "init_state_dict"
    ]
    model = ActorCritic(_space_from_meta({"obs_mode": now, "obs_shape": [many]}), 8)
    model.load_state_dict(given)
    old = ActorCritic(_space_from_meta({"obs_mode": before, "obs_shape": [few]}), 8)
    old.load_state_dict(start)
    seen = torch.randn(5, many)
    torch.testing.assert_close(model.actor(seen), old.actor(seen[:, :few]))
    torch.testing.assert_close(model.critic(seen), old.critic(seen[:, :few]))
    _checkpoint(tmp_path / "old.pt", 160)
    with pytest.raises(SystemExit, match="has obs_mode='dkong'"):
        run(*("--game", "dkong", "--obs-mode", "dkong_wide"), "--resume", str(tmp_path / "old.pt"))


def test_a_checkpoint_is_not_resumed_into_a_narrower_view(run, tmp_path):
    _checkpoint(tmp_path / "start.pt", barrel_feature_count("dkong_levels", 8), "dkong_levels")
    with pytest.raises(SystemExit, match="obs_mode='dkong_levels', args give 'dkong'"):
        run(*DKONG, "--resume", str(tmp_path / "start.pt"))


def test_critic_warmup_reaches_the_trainer(run):
    assert run(*DKONG, "--critic-warmup", "3")["config"].critic_warmup == 3


def test_starts_wrap_the_barrel_screen_only(run):
    argv = (*DKONG, "--barrel-screen", "--starts", "x", "--start-prob", "0.3")
    wrapper = run(*argv)["env"]["wrapper"]
    assert wrapper.func is BarrelStarts
    assert wrapper.keywords == {"starts": "x", "start_prob": 0.3, "levels": [1]}
    assert run(*argv, "--levels", "1,3,5")["env"]["wrapper"].keywords["levels"] == [1, 3, 5]
    with pytest.raises(SystemExit, match="needs --barrel-screen"):
        run(*DKONG, "--starts", "x", "--start-prob", "0.3")
    with pytest.raises(SystemExit, match="needs --start-prob"):
        run(*DKONG, "--barrel-screen", "--starts", "x")


def test_near_deaths_wraps_pacman_only(run):
    wrapper = run("--near-deaths", "0.8")["env"]["wrapper"]
    assert wrapper.func is PacmanLives
    assert wrapper.keywords == {"start_prob": 0.8}
    assert run()["env"]["wrapper"] is None
    with pytest.raises(SystemExit, match="for Pac-Man, not dkong"):
        run(*DKONG, "--near-deaths", "0.8")


def test_pacman_level_wraps_the_training_envs_and_moves_the_delay_to_the_jump(run):
    env = run("--pacman-level", "21")["env"]
    assert env["wrapper"].func is PacmanStart
    assert env["wrapper"].keywords == {"level": 21, "delay_max_frames": 30}
    assert env["start_delay_max_frames"] == 0
    env = run("--pacman-level", "21", "--near-deaths", "0.8", "--start-delay-max-frames", "7")[
        "env"
    ]
    assert env["start_delay_max_frames"] == 0
    assert env["wrapper"].__name__ == "both"
    with pytest.raises(SystemExit, match="for Pac-Man, not dkong"):
        run(*DKONG, "--pacman-level", "21")
    with pytest.raises(SystemExit, match="must be 1 to 256"):
        run("--pacman-level", "0")


def test_the_gate_plays_a_pacman_level_start_at_that_level(run, tmp_path, monkeypatch):
    monkeypatch.setattr(train_ppo, "ROOT", tmp_path)
    played = []

    def evaluate(game, policy, seeds, **kw):
        played.append((kw.get("start_level"), kw.get("stop_after_level")))
        metrics = ("highest_level", "screens_cleared", "score", "dots_eaten", "ghosts_eaten")
        return {f"mean_{name}": 1.0 for name in metrics}

    monkeypatch.setattr(train_ppo, "evaluate_policy", evaluate)
    meta = {"obs_mode": "maze_turns", "obs_shape": [150]}
    net = ActorCritic(_space_from_meta(meta), 5)

    def reach_a_checkpoint(on_checkpoint, **kw):
        on_checkpoint(100, net, PPOConfig())

    run(
        "--obs-mode",
        "maze_turns",
        "--pacman-level",
        "21",
        "--gate-stop-after-level",
        "25",
        "--run-name",
        "p",
        during=reach_a_checkpoint,
    )
    assert played == [(21, 25)]
    _, saved = load_checkpoint(str(tmp_path / "CHECKPOINT_DIR" / "p" / "step_0000100.pt"))
    assert saved["start_level"] == 21


def test_a_full_game_gate_starts_a_level_21_champion_on_level_one(run, tmp_path, monkeypatch):
    monkeypatch.setattr(train_ppo, "ROOT", tmp_path)
    started = []

    def evaluate(game, policy, seeds, *, start_level, **kw):
        started.append(start_level)
        metrics = ("highest_level", "screens_cleared", "score", "dots_eaten", "ghosts_eaten")
        return {f"mean_{name}": 1.0 for name in metrics}

    monkeypatch.setattr(train_ppo, "evaluate_policy", evaluate)
    meta = {"game": "pacman", "obs_mode": "maze_turns", "obs_shape": [150], "frame_skip": 4}
    meta |= {"stack_frames": 4, "obs_size": [84, 84], "downscale": "area", "n_actions": 5}
    net = ActorCritic(_space_from_meta(meta), 5)
    champion = tmp_path / "CHECKPOINT_DIR" / "pacman_champion.pt"
    champion.parent.mkdir(exist_ok=True)
    save_checkpoint(str(champion), net, PPOConfig(), meta=meta | {"start_level": 21})

    def reach_a_checkpoint(on_checkpoint, **kw):
        on_checkpoint(100, net, PPOConfig())

    run("--obs-mode", "maze_turns", "--run-name", "p", during=reach_a_checkpoint)
    assert started == [None, None]


def test_no_gate_only_saves_checkpoints(run, monkeypatch):
    saved = []
    monkeypatch.setattr(train_ppo, "save_checkpoint", lambda path, *a, **kw: saved.append(path))
    monkeypatch.setattr(train_ppo, "evaluate_policy", lambda *a, **kw: pytest.fail("played"))
    run(*DKONG, "--no-gate")["on_checkpoint"](5, None, None)
    assert len(saved) == 1


def test_a_gate_below_the_mark_ends_the_run(run, tmp_path, monkeypatch):
    monkeypatch.setattr(train_ppo, "ROOT", tmp_path)
    clears = iter([0, 2, 1])
    metrics = ("highest_level", "screens_cleared", "score", "dots_eaten", "ghosts_eaten")
    metrics = {f"mean_{name}": 1.0 for name in metrics}

    def evaluate(*args, **kw):
        return metrics | {"level1_clears": next(clears)}

    monkeypatch.setattr(train_ppo, "evaluate_policy", evaluate)
    # Only the candidate plays.
    monkeypatch.setattr(train_ppo, "compare_summaries", lambda *a: (False, "kept"))
    ended = []

    def reach_checkpoints(on_checkpoint, **kw):
        net = ActorCritic(_space_from_meta({"obs_mode": "dkong", "obs_shape": [111]}), 8)
        ended.extend(on_checkpoint(step, net, PPOConfig()) for step in (500, 1000, 1500))

    argv = (*DKONG, "--run-name", "r", "--gate-mark", "level1_clears", "2", "1000")
    with pytest.raises(SystemExit) as stop:
        run(*argv, during=reach_checkpoints)
    assert stop.value.code == train_ppo.MARK_MISSED
    assert ended == [False, False, True]
    assert (tmp_path / "CHECKPOINT_DIR" / "r" / "step_0001500.pt").exists()
    records = (tmp_path / "RUN_DIR" / "r" / "train.jsonl").read_text().splitlines()
    assert json.loads(records[-1]) == {
        "type": "mark_missed",
        "step": 1500,
        "reason": "level1_clears in 1 of 20 gate games, 2 asked from step 1000 on",
    }


def test_a_gate_mark_needs_gates_and_a_mark_they_can_reach(run, capsys):
    mark = ("--gate-mark", "level1_clears")
    for words, message in (
        ((*mark, "2", "1000", "--no-gate"), "gate games that --no-gate leaves out"),
        ((*mark, "21", "1000"), "21 games cannot be asked of 20"),
    ):
        with pytest.raises(SystemExit):
            run(*words)
        assert message in capsys.readouterr().err
