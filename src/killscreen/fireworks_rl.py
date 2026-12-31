"""Reusable Fireworks serverless RL plumbing for text-observation Pac-Man.

The model sees the compact text maze from ``killscreen.text.render_state`` and
emits one legal action name per turn.  The game steps a fast simulator
environment and pays only the game definition's state-based reward.  No planner
labels, route files or scripted action selection are used.

The cookbook imports live behind small functions so this module can be imported
and unit tested without the Fireworks SDK or cookbook installed.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from killscreen.fireworks_env import append_extra_site_packages
from killscreen.fireworks_env import load_api_key as load_api_key

append_extra_site_packages()

from killscreen.pacman_text import SimPacmanTextEnv, system_prompt  # noqa: E402
from killscreen.sim_env import SimPacmanEnv  # noqa: E402
from killscreen.text import parse_action  # noqa: E402

logger = logging.getLogger(__name__)


@dataclass
class EpisodeConfig:
    board: str | Path | dict[str, Any]
    level: int = 21
    sticky_action_prob: float = 0.25
    start_delay_max_frames: int = 30
    frame_skip: int = 4
    max_episode_steps: int = 32
    end_on_level_clear: bool = True
    reward_scale: float = 1.0
    random_directions: Any = None
    max_prompt_tokens: int | None = None
    system_prompt: str | None = None


@dataclass
class EpisodeResult:
    row_id: str
    seed: int
    reward: float
    traces: list[dict[str, Any]] = field(default_factory=list)
    actions: list[str] = field(default_factory=list)
    parse_failures: int = 0
    steps: int = 0
    score: int = 0
    level_display: int = 0
    lives: int = 0
    dots_eaten: int = 0
    dots_remaining: int = 0
    terminated: bool = False
    truncated: bool = False
    finish_reason: str = "stop"
    error: str | None = None
    prompt_tokens_last: int = 0
    completion_tokens: int = 0

    def summary(self) -> dict[str, Any]:
        return {
            "row_id": self.row_id,
            "seed": self.seed,
            "reward": self.reward,
            "steps": self.steps,
            "score": self.score,
            "level_display": self.level_display,
            "lives": self.lives,
            "dots_eaten": self.dots_eaten,
            "dots_remaining": self.dots_remaining,
            "parse_failures": self.parse_failures,
            "terminated": self.terminated,
            "truncated": self.truncated,
            "turns": len(self.traces),
            "prompt_tokens_last": self.prompt_tokens_last,
            "completion_tokens": self.completion_tokens,
            **({"error": self.error} if self.error else {}),
        }


def append_turn_close(completion_ids: Sequence[int], close_ids: Sequence[int]) -> list[int]:
    """Return completion tokens followed by a turn close, without doubling it."""
    completion = [int(t) for t in completion_ids]
    close = [int(t) for t in close_ids]
    for overlap in range(min(len(completion), len(close)), 0, -1):
        if completion[-overlap:] == close[:overlap]:
            return completion + close[overlap:]
    return completion + close


def extract_message_text(message: Any) -> str:
    """Join text parts from a cookbook or OpenAI-style message dict."""
    if not isinstance(message, dict):
        return str(message)
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                parts.append(str(part.get("text", "")))
        return "".join(parts)
    return "" if content is None else str(content)


def completion_tokens(completion: Any) -> tuple[list[int], list[float], str]:
    """Extract completion token ids, sampling logprobs and finish reason."""
    prompt_len = int(getattr(completion, "prompt_len", 0))
    full_tokens = [int(t) for t in getattr(completion, "full_tokens", [])]
    if prompt_len < 0 or prompt_len > len(full_tokens):
        raise ValueError(f"bad prompt_len {prompt_len} for {len(full_tokens)} full tokens")
    out_tokens = full_tokens[prompt_len:]
    raw_logprobs = getattr(completion, "sampling_logprobs", None)
    if raw_logprobs is None:
        raise ValueError("completion has no sampling_logprobs")
    values = list(raw_logprobs)
    out_len = len(out_tokens)
    if bool(getattr(completion, "logprobs_echoed", False)):
        full_len = prompt_len + out_len
        if len(values) == full_len:
            values = values[prompt_len:]
        elif len(values) == max(0, full_len - 1):
            values = values[max(0, prompt_len - 1) :]
    if len(values) != out_len:
        raise ValueError(
            f"completion logprobs misaligned: got {len(values)}, expected {out_len}"
        )
    if any(value is None for value in values):
        raise ValueError("completion has null sampling_logprobs")
    return out_tokens, [float(value) for value in values], str(
        getattr(completion, "finish_reason", "stop")
    )


def validate_trace_prefixes(traces: Sequence[dict[str, Any]]) -> None:
    """Raise if a turn prompt does not extend the previous prompt and completion."""
    for index in range(1, len(traces)):
        prev = traces[index - 1]
        current = traces[index]
        prefix = [int(t) for t in prev["prompt_ids"]] + [
            int(t) for t in prev["completion_ids"]
        ]
        prompt = [int(t) for t in current["prompt_ids"]]
        if prompt[: len(prefix)] != prefix:
            raise ValueError(f"turn {index} prompt does not extend the previous turn")
        for trace in (prev, current):
            if len(trace["completion_logprobs"]) != len(trace["completion_ids"]):
                raise ValueError("trace completion logprobs are misaligned")


async def play_episode(
    *,
    adapter: Any,
    sample_fn: Callable[..., Awaitable[Any]],
    sample_kwargs: dict[str, Any],
    row: dict[str, Any],
    config: EpisodeConfig,
    sample_index: int = 0,
) -> EpisodeResult:
    """Play one text-observation episode and return its token traces and game reward."""
    del sample_index  # the row seed fixes the episode; completions differ by sampling
    seed = int(row.get("seed", 0))
    level = int(row.get("level", config.level))
    base_env = SimPacmanEnv(
        config.board,
        level=level,
        sticky_action_prob=config.sticky_action_prob,
        start_delay_max_frames=config.start_delay_max_frames,
        frame_skip=config.frame_skip,
        obs_mode="maze",
        end_on_level_clear=config.end_on_level_clear,
        random_directions=config.random_directions,
    )
    env = SimPacmanTextEnv(base_env)
    traces: list[dict[str, Any]] = []
    actions: list[str] = []
    parse_failures = 0
    total_reward = 0.0
    finish_reason = "stop"
    error: str | None = None
    terminated = False
    truncated = False
    last_prompt_tokens = 0
    last_completion_tokens = 0
    try:
        observation, info = env.reset(seed=seed)
        game = base_env.game
        action_names = game.action_names()
        prompt_text = (
            config.system_prompt
            if config.system_prompt is not None
            else system_prompt(env)
        )
        messages = [
            {"role": "system", "content": prompt_text},
            {"role": "user", "content": observation},
        ]
        prompt_ids = adapter.build_prompt(messages)
        stop_ids = list(adapter.stop_ids())

        for step_index in range(int(config.max_episode_steps)):
            if (
                config.max_prompt_tokens is not None
                and len(prompt_ids) >= int(config.max_prompt_tokens)
            ):
                break
            last_prompt_tokens = len(prompt_ids)
            completion = await sample_fn(prompt_ids, **sample_kwargs)
            if completion is None:
                error = "no completion"
                break
            try:
                out_tokens, out_logprobs, finish_reason = completion_tokens(completion)
            except ValueError as exc:
                error = str(exc)
                break
            if not out_tokens:
                error = "empty completion"
                break
            last_completion_tokens = len(out_tokens)
            try:
                text, clean = adapter.parse_completion(out_tokens)
            except Exception:
                text, clean = "", False
            action = parse_action(text, action_names)
            parse_ok = action is not None
            if action is None:
                parse_failures += 1
                action = "noop"
            action_idx = action_names.index(action)
            observation, reward, terminated, truncated, info = env.step(action_idx)
            step_reward = float(reward) * float(config.reward_scale)
            total_reward += step_reward
            traces.append(
                {
                    "prompt_ids": [int(t) for t in prompt_ids],
                    "completion_ids": [int(t) for t in out_tokens],
                    "completion_logprobs": [float(value) for value in out_logprobs],
                    "step_reward": step_reward,
                    "action": action,
                    "parse_ok": parse_ok,
                    "clean_stop": bool(clean),
                }
            )
            actions.append(action)
            if terminated or truncated:
                break
            if step_index + 1 >= int(config.max_episode_steps):
                break
            prompt_ids = (
                list(prompt_ids)
                + append_turn_close(out_tokens, stop_ids)
                + list(adapter.render_user(observation, 3 + 2 * step_index))
            )
        final_state = base_env.last_state
        return EpisodeResult(
            row_id=str(row.get("id", seed)),
            seed=seed,
            reward=total_reward,
            traces=traces,
            actions=actions,
            parse_failures=parse_failures,
            steps=len(actions),
            score=int(final_state.get("score", 0)),
            level_display=int(info.get("level_display", 0)),
            lives=int(final_state.get("lives", 0)),
            dots_eaten=int(final_state.get("dots_eaten", 0)),
            dots_remaining=int(final_state.get("dots_remaining", 0)),
            terminated=bool(terminated),
            truncated=bool(truncated),
            finish_reason=finish_reason,
            error=error,
            prompt_tokens_last=last_prompt_tokens,
            completion_tokens=last_completion_tokens,
        )
    finally:
        env.close()


def make_rows(seed_base: int, count: int, *, level: int = 21) -> list[dict[str, Any]]:
    """Build deterministic training rows with fresh seed ids."""
    if count < 1:
        raise ValueError("row count must be >= 1")
    return [
        {
            "id": f"pacman-{int(seed_base) + index}",
            "seed": int(seed_base) + index,
            "level": int(level),
        }
        for index in range(int(count))
    ]


class CookbookRendererAdapter:
    """Adapter around the cookbook renderer and tokenizer for token traces."""

    def __init__(self, renderer: Any, tokenizer: Any) -> None:
        from training.renderer.base import RenderContext
        from training.utils.supervised import normalize_messages

        self.renderer = renderer
        self.tokenizer = tokenizer
        self._render_context = RenderContext
        self._normalize_messages = normalize_messages

    def build_prompt(self, messages: list[dict[str, Any]]) -> list[int]:
        normalized = self._normalize_messages(messages)
        model_input = self.renderer.build_generation_prompt(normalized)
        tokens: list[int] = []
        for chunk in model_input.chunks:
            chunk_tokens = getattr(chunk, "tokens", None)
            if chunk_tokens is None:
                raise TypeError("text adapter requires encoded text chunks only")
            tokens.extend(int(t) for t in chunk_tokens)
        return tokens

    def _message_tokens(self, message: dict[str, Any], idx: int) -> list[int]:
        rendered = self.renderer.render_message(
            message,
            self._render_context(idx=idx, is_last=True),
        )
        tokens: list[int] = []
        if rendered.header is not None:
            tokens.extend(int(t) for t in rendered.header.tokens)
        for chunk in rendered.output:
            tokens.extend(int(t) for t in chunk.tokens)
        if rendered.stop_overlap is not None:
            tokens.extend(int(t) for t in rendered.stop_overlap.tokens)
        return tokens

    def render_user(self, text: str, idx: int) -> list[int]:
        return self._message_tokens({"role": "user", "content": text}, idx)

    def encode_assistant(self, text: str, idx: int = 0) -> list[int]:
        return self._message_tokens({"role": "assistant", "content": text}, idx)

    def stop_ids(self) -> list[int]:
        stops = self.renderer.get_stop_sequences()
        out: list[int] = []
        for stop in stops:
            if isinstance(stop, int):
                out.append(stop)
            else:
                out.extend(
                    int(t) for t in self.tokenizer.encode(str(stop), add_special_tokens=False)
                )
        return out

    def parse_completion(self, tokens: list[int]) -> tuple[str, bool]:
        message, termination = self.renderer.parse_response(list(tokens))
        clean = (
            termination.is_clean
            if hasattr(termination, "is_clean")
            else bool(termination)
        )
        return extract_message_text(message), bool(clean)

    def decode(self, tokens: list[int]) -> str:
        return str(self.tokenizer.decode(list(tokens), skip_special_tokens=False))


class ByteAdapter:
    """Tiny tokenizer-free adapter for local tests and dry runs."""

    def build_prompt(self, messages: list[dict[str, Any]]) -> list[int]:
        text = "\n".join(
            f"{message.get('role')}:{message.get('content')}" for message in messages
        )
        return list(text.encode("utf-8"))

    def render_user(self, text: str, idx: int) -> list[int]:
        del idx
        return list(f"\nuser:{text}".encode())

    def encode_assistant(self, text: str, idx: int = 0) -> list[int]:
        del idx
        return list(text.encode("utf-8"))

    def stop_ids(self) -> list[int]:
        return []

    def parse_completion(self, tokens: list[int]) -> tuple[str, bool]:
        return bytes(int(t) & 0xFF for t in tokens).decode("utf-8", errors="replace"), True

    def decode(self, tokens: list[int]) -> str:
        return bytes(int(t) & 0xFF for t in tokens).decode("utf-8", errors="replace")


def _build_adapter(setup: Any, renderer_name: str) -> Any:
    from training.utils import build_renderer

    renderer = build_renderer(
        setup.tokenizer,
        setup.tokenizer_id,
        renderer_name,
        load_image_processor=False,
        base_model=getattr(setup, "base_model", None),
    )
    return CookbookRendererAdapter(renderer, setup.tokenizer)


def _pack_episode(result: EpisodeResult) -> Any:
    from training.utils.rl.rollout.turn_traces import turn_traces_to_sample
    from training.utils.rl.rollout.types import RolloutRun

    sample = turn_traces_to_sample(
        result.traces,
        reward=float(result.reward),
        finish_reason=result.finish_reason,
    )
    return RolloutRun(segments=[sample])


def make_rollout_fn(
    setup: Any,
    *,
    task: EpisodeConfig,
    renderer_name: str = "",
) -> Callable[..., Awaitable[Any]]:
    """Build the cookbook serverless rollout function for one episode per call."""
    adapter = _build_adapter(setup, renderer_name)
    sampler = setup.sampler
    base_sample_kwargs = dict(setup.sample_kwargs)
    stop_ids = adapter.stop_ids()

    async def rollout_fn(
        row: dict[str, Any],
        sample_index: int = 0,
        evaluation: bool = False,
        **kwargs: Any,
    ) -> Any:
        del evaluation, kwargs
        call_kwargs = dict(base_sample_kwargs)
        call_kwargs["n"] = 1
        if stop_ids:
            call_kwargs["stop"] = stop_ids

        async def sample_fn(prompt_ids: list[int], **sample_kwargs: Any) -> Any:
            completions = await sampler.sample_with_prompt_tokens(
                prompt_ids, **sample_kwargs
            )
            return completions[0] if completions else None

        try:
            result = await play_episode(
                adapter=adapter,
                sample_fn=sample_fn,
                sample_kwargs=call_kwargs,
                row=row,
                config=task,
                sample_index=sample_index,
            )
        except Exception:
            logger.exception("Pac-Man rollout failed; dropping sample")
            return None
        if result.error or not result.traces:
            if result.error:
                logger.warning("Pac-Man rollout dropped: %s", result.error)
            return None
        return _pack_episode(result)

    return rollout_fn
