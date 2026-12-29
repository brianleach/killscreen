# Fireworks free-tier Pac-Man RL pilot

A reusable runner for a pure game-reward RL pilot on Fireworks Serverless
Training. The policy reads a compact text view of Pac-Man and emits one legal
action name. Our code steps the fast simulator, pays the game definition's
state-based reward, records token-in/token-out turns and hands them to the
cookbook serverless RL recipe with `training_tier="free"`.

There are no planner labels, no route files and no scripted action selection in
the training path. The only model input is the text observation and the only
training signal is the Pac-Man reward from `games/pacman.toml`.

## Files

- `src/killscreen/text.py`: adds `action_instructions`, shared by
  `action_prompt` and the multi-turn system prompt.
- `src/killscreen/sim_env.py`: adds `current_vram()` so the simulator's video
  RAM can be rendered with the existing text layout.
- `src/killscreen/pacman_text.py`: `SimPacmanTextEnv`, a deterministic text
  observation wrapper around `SimPacmanEnv`.
- `src/killscreen/fireworks_rl.py`: episode loop, token trace assembly, cookbook
  renderer adapter, rollout factory and byte adapter for local tests.
- `src/killscreen/fireworks_env.py`: key loading and optional extra site path,
  free of gymnasium and simulator imports.
- `scripts/train_fireworks_rl.py`: dry run and free-tier serverless RL launcher.
- `scripts/promote_fireworks_rl.py`: list and promote the final sampler snapshot.
- `scripts/eval_fireworks_rl.py`: evaluate a saved sampler snapshot on the
  simulator with the same text observation and action parser.
- `tests/test_fireworks_rl.py`: synthetic-board and mocked-sampler tests.

## Observation, action and reward

The observation is `killscreen.text.render_state`, the same compact 31 by 28
maze grid plus status line used by the distillation text view. The system prompt
is `action_instructions(game)`, the header used by `action_prompt`. Each turn's
user message is the new maze and status after the previous action. The action
names are the game definition's actions: `noop`, `up`, `down`, `left`, `right`.

The model reply is parsed with `killscreen.text.parse_action`. A reply with no
legal action name is stepped as `noop` so the episode still advances and the
reward stays purely a game reward. Invalid replies are counted in the episode
summary and still appear in the token traces.

Reward comes from `SimPacmanEnv`, which uses `compute_reward` with the
`[reward]` section of `games/pacman.toml`: score delta (dots, energizers,
ghosts, fruit), death penalty and level clear bonus. An episode's scalar reward
for GRPO is the sum of those game rewards over its steps. No format reward or
planner shaping is added.

Multi-turn prompts are built token-natively. Inkling's renderer has the
sequence extension property, so each next prompt is the previous prompt, the
raw completion, a turn close if needed, and the rendered next user message.
`turn_traces_to_sample` packs the episode into one training sample with loss
only on generated tokens.

## Runtime assets and clean-room rules

The real board JSON and frightened-turn table are runtime paths, for example
`data/sim/board_l21.json` and a local `rng_cand.npy`. Never commit boards,
traces, states, routes, recordings or checkpoints. Unit tests build a made-up
28 by 31 board in a temporary directory and make no network calls.

The Fireworks venv is `/tmp/opencode/fireworks-venv` and the cookbook is
`/tmp/opencode/fireworks-cookbook`. That venv does not contain gymnasium or the
compiled `killscreen_sim` extension, so set `KILLSCREEN_SITE_PACKAGES` to the
project venv site-packages directory. The helper appends it after the Fireworks
site-packages, so Fireworks, torch and transformers stay from the Fireworks
venv.

The API key is read at runtime from `FIREWORKS_API_KEY` or from the env file
under `--env-file` (default `/home/bleach/code/insert-coin/.env`). It is never
printed.

## Dry run

Dry run is local and makes no network call. It runs one episode with a stub
action cycle to exercise the simulator, text wrapper, token traces and reward
plumbing. With the project venv it falls back to a byte adapter if the cookbook
is not importable. With the Fireworks venv it uses the real Inkling tokenizer
and renderer when cached.

```bash
PYTHONPATH=src /home/bleach/code/killscreen/.venv/bin/python \
  scripts/train_fireworks_rl.py --dry-run \
  --board data/sim/board_l21.json \
  --run-dir runs/fireworks_dry_run
```

Or with the real renderer:

```bash
KILLSCREEN_SITE_PACKAGES=/home/bleach/code/killscreen/.venv/lib/python3.12/site-packages \
PYTHONPATH=src:/tmp/opencode/fireworks-cookbook \
/tmp/opencode/fireworks-venv/bin/python \
  scripts/train_fireworks_rl.py --dry-run \
  --board data/sim/board_l21.json \
  --run-dir runs/fireworks_dry_run
```

## Real free-tier pilot

Do not launch this while another free run on the same account and model is
active. The free tier allows one active run per account per model, costs $0 for
training and in-session checkpoint sampling, uses spare capacity and can be
slower than paid runs. Deployments are priced separately. Defaults are chosen
for a small pilot: 8 rows, 1 epoch, 2 prompt groups per step, 4 completions per
prompt (4 optimizer steps), 32 episode steps, LoRA rank 16 and alpha 32,
Inkling 2 Small with `thinkingmachines/Inkling-2-Small` and renderer
`inkling2_disable_thinking`.

```bash
KILLSCREEN_SITE_PACKAGES=/home/bleach/code/killscreen/.venv/lib/python3.12/site-packages \
PYTHONPATH=src:/tmp/opencode/fireworks-cookbook \
/tmp/opencode/fireworks-venv/bin/python -u scripts/train_fireworks_rl.py \
  --board data/sim/board_l21.json \
  --random-directions /path/to/runtime_rng_cand.npy \
  --env-file /home/bleach/code/insert-coin/.env \
  --base-model accounts/fireworks/models/inkling-2-small \
  --tokenizer-model thinkingmachines/Inkling-2-Small \
  --renderer-name inkling2_disable_thinking \
  --training-tier free \
  --seed-base 910000 --rows 8 --epochs 1 \
  --prompt-groups-per-step 2 --completions-per-prompt 4 \
  --max-episode-steps 32 --max-completion-tokens 64 --max-seq-len 16384 \
  --run-dir runs/fireworks_pacman_pilot
```

The run directory receives `metrics.jsonl`, `result.json`, `summary.json` and
the cookbook progress files. `result.json` holds `training_session`,
`final_sampler_snapshot`, `final_training_checkpoint`, `steps` and related
fields. `final_sampler_snapshot` is the sampler checkpoint that
`create_sampling_client(model_path=...)` loads. The training checkpoint is for
resuming training, not for sampling.

The script leaves the training session open so its checkpoints can be promoted
or sampled. Delete the session after promoting anything you want to keep to
release the free-tier slot.

## Promote the checkpoint

List the session checkpoints first if needed:

```bash
PYTHONPATH=src:/tmp/opencode/fireworks-cookbook \
/tmp/opencode/fireworks-venv/bin/python scripts/promote_fireworks_rl.py \
  --run-dir runs/fireworks_pacman_pilot --list
```

Promote the final sampler snapshot to a model ID. `--delete-session` closes the
session after promotion and releases the free-tier slot:

```bash
PYTHONPATH=src:/tmp/opencode/fireworks-cookbook \
/tmp/opencode/fireworks-venv/bin/python scripts/promote_fireworks_rl.py \
  --run-dir runs/fireworks_pacman_pilot \
  --output-model-id pacman-rl-pilot-1 \
  --delete-session
```

The script validates the model ID, promotes the matching checkpoint with the
run's base model, writes `promoted.json` and prints the model resource
`accounts/<account>/models/<output_model_id>`. Checkpoint storage is currently
included at no charge; no public page states a storage price for promoted LoRA
models, so the model simply stays on the account.

## Point an inference or eval client at the result

### Sampler snapshot client

Use the `final_sampler_snapshot` path with a serverless
`FiretitanServiceClient`:

```python
from fireworks.training.sdk import FiretitanServiceClient
from training.utils.serverless import serverless_base_url
from training.utils.tokenizers import load_tokenizer

service = FiretitanServiceClient(
    api_key=os.environ["FIREWORKS_API_KEY"],
    base_url=serverless_base_url("https://api.fireworks.ai"),
)
tokenizer = load_tokenizer(
    "thinkingmachines/Inkling-2-Small",
    base_model="accounts/fireworks/models/inkling-2-small",
)
sampler = service.create_sampling_client(
    model_path=snapshot,
    tokenizer=tokenizer,
)
# sampler.deployment_sampler.sample_with_prompt_tokens(prompt_ids, ...)
```

Sampling outside a free training session may be billed. Check the run's tier
and cost rules before running evaluation.

The simulator eval helper uses the same text observation, action parser and
episode loop as training:

```bash
KILLSCREEN_SITE_PACKAGES=/home/bleach/code/killscreen/.venv/lib/python3.12/site-packages \
PYTHONPATH=src:/tmp/opencode/fireworks-cookbook \
/tmp/opencode/fireworks-venv/bin/python scripts/eval_fireworks_rl.py \
  --model-path "$(python -c 'import json; print(json.load(open("runs/fireworks_pacman_pilot/result.json"))["final_sampler_snapshot"])')" \
  --board data/sim/board_l21.json \
  --random-directions /path/to/runtime_rng_cand.npy \
  --num-games 4 --seed-base 920000 \
  --out-jsonl runs/fireworks_pacman_pilot/eval.jsonl
```

The eval script prints one JSON line per game and an aggregate summary. Use
fresh held-out seeds, not the training seed block.

### Promoted model

After promotion, deploy the model on a replica and call chat completions with
the same system and user messages. Deployment is billed per GPU-hour while it
runs, so delete it in a `finally` block. The training prompt used the Inkling
renderer with `reasoning_effort=0` (`inkling2_disable_thinking`); make sure the
serving request uses the same effort/template so the prompt matches training.

```python
import time
from fireworks import Fireworks

client = Fireworks(account_id=account)
model = "accounts/<account>/models/pacman-rl-pilot-1"
shape = client.deployment_shape_versions.match_for_model(model).deployment_shape_versions[0].name
dep = client.deployments.create(
    base_model=model,
    deployment_id="pacman-rl-pilot-1",
    deployment_shape=shape.split("/versions/")[0],
    min_replica_count=1,
    max_replica_count=1,
)
try:
    while (state := client.deployments.get("pacman-rl-pilot-1").state) != "READY":
        if state == "FAILED":
            raise RuntimeError(f"deployment failed: {state}")
        time.sleep(30)
    response = client.chat.completions.create(
        model=f"{model}#{dep.name}",
        messages=[
            {"role": "system", "content": "You are playing Pac-Man. Choose Pac-Man's next action from: noop, up, down, left, right. Reply with the action name only."},
            {"role": "user", "content": "maze:\n...\nstatus: ..."},
        ],
    )
    print(response.choices[0].message.content)
finally:
    client.deployments.delete("pacman-rl-pilot-1", ignore_checks=True)
```

For the exact state text, use `killscreen.pacman_text.SimPacmanTextEnv` or
`killscreen.text.render_state`. Parse replies with `killscreen.text.parse_action`.
The promoted model can also be removed with `client.models.delete(...)` if it
is no longer needed.

## Live free-tier smoke results (December 28, 2026)

- SFT smoke: 400 rows, 25 steps, batch size 16, LoRA rank 16 on Inkling 2 Small. It
  completed in 49 minutes, final loss 0.277, and the inference LoRA checkpoint was promoted
  as `accounts/bleach/models/pacman-sft-inkling-smoke`. This was an imitation pipeline
  check on teacher-labelled rows, not a gameplay evaluation.
- RL smoke: 2 rows, 2 completions per prompt, 8 episode steps, 1 epoch. Rollout sampling
  took 20 minutes for 4 short episodes and produced zero optimizer steps because both
  groups were filtered for no reward variance. The training session was deleted.
- Free-tier sampling is too slow for iterative RL at this scale. Post-training serving is
  billed, and adapter download requires interactive `firectl signin`.

The Fireworks runner remains a documented side experiment, not the main Pac-Man learner.

## What remains unverified

No Fireworks training session was launched while building this runner. The
following are unverified until a real free-tier run is done: the live Inkling 2
Small rollout/training loop, free-tier capacity and wall time, reward learning
or board-clear performance, promotion against a real session, sampler snapshot
sampling after a run ends, and the exact serving effort parameter for a
promoted Inkling model. The dry run was verified locally with the cached
Inkling tokenizer and renderer and with the byte adapter fallback.
