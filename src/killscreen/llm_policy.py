"""LLM policies for text-mode Killscreen environments.

The prompt is the text observation rendered by `killscreen.text.action_prompt`,
sent as a single user message exactly as in the Flywheel training rows. Local
transformers/PEFT adapters and OpenAI-compatible chat completion endpoints
(such as Fireworks) share the same message format, action parsing and invalid
action fallback.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from killscreen.text import parse_action

DEFAULT_CHAT_TEMPLATE_KWARGS = {"enable_thinking": False}
FIREWORKS_BASE_URL = "https://api.fireworks.ai/inference/v1"
OPENAI_BASE_URL = "https://api.openai.com/v1"


class LLMBackendError(RuntimeError):
    """A chat completion request failed or returned an unusable response."""


def build_messages(obs_text: str) -> list[dict[str, str]]:
    """The messages list used by training rows and every chat backend."""
    return [{"role": "user", "content": obs_text}]


def chat_prompt(
    tokenizer: Any,
    obs_text: str,
    chat_template_kwargs: Mapping[str, Any] | None = None,
) -> str:
    """Apply the tokenizer's chat template to one text observation."""
    return tokenizer.apply_chat_template(
        build_messages(obs_text),
        tokenize=False,
        add_generation_prompt=True,
        **dict(chat_template_kwargs or {}),
    )


class LLMPolicy:
    """Turn a text-observation reply function into a Killscreen policy.

    A reply that does not parse to one of the game's actions counts as invalid
    and falls back to `fallback_action` (noop when present, else action 0).
    """

    def __init__(
        self,
        reply_fn: Callable[[str], str],
        actions: Sequence[str],
        *,
        fallback_action: str | None = "noop",
    ) -> None:
        self.reply_fn = reply_fn
        self.actions = list(actions)
        if not self.actions:
            raise ValueError("actions must not be empty")
        if fallback_action in self.actions:
            self.fallback_index = self.actions.index(fallback_action)
        else:
            self.fallback_index = 0
        self.steps = 0
        self.invalid = 0

    @property
    def stats(self) -> dict[str, int]:
        return {"steps": self.steps, "invalid": self.invalid}

    def __call__(self, obs_text: str, info: dict | None = None) -> int:
        self.steps += 1
        reply = self.reply_fn(obs_text)
        action = parse_action((reply or "").strip(), self.actions)
        if action is None:
            self.invalid += 1
            return self.fallback_index
        return self.actions.index(action)


class LocalTransformersBackend:
    """A local Hugging Face model, optionally with a PEFT adapter."""

    def __init__(
        self,
        base_model: str,
        adapter: str | None = None,
        *,
        chat_template_kwargs: Mapping[str, Any] | None = None,
        max_new_tokens: int = 8,
        device: str = "cuda",
        model: Any = None,
        tokenizer: Any = None,
    ) -> None:
        self.base_model = base_model
        self.adapter = adapter
        self.chat_template_kwargs = dict(chat_template_kwargs or {})
        self.max_new_tokens = max_new_tokens
        self.device = device
        if tokenizer is None:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(base_model)
        if model is None:
            import torch
            from transformers import AutoModelForCausalLM

            model = AutoModelForCausalLM.from_pretrained(
                base_model, torch_dtype=torch.bfloat16, device_map=device
            )
            if adapter:
                from peft import PeftModel

                model = PeftModel.from_pretrained(model, adapter)
            model.eval()
        self.model = model
        self.tokenizer = tokenizer

    def prompt(self, obs_text: str) -> str:
        return chat_prompt(self.tokenizer, obs_text, self.chat_template_kwargs)

    def reply(self, obs_text: str) -> str:
        import torch

        prompt = self.prompt(obs_text)
        ids = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(
            self.model.device
        )
        with torch.no_grad():
            out = self.model.generate(
                **ids,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )
        return self.tokenizer.decode(out[0][ids["input_ids"].shape[1] :], skip_special_tokens=True)


class OpenAIChatBackend:
    """OpenAI-compatible chat completions, used for Fireworks and local servers."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str | None = None,
        api_key_env: str = "FIREWORKS_API_KEY",
        chat_template_kwargs: Mapping[str, Any] | None = None,
        max_tokens: int = 8,
        temperature: float = 0.0,
        timeout: float = 60.0,
        extra_body: Mapping[str, Any] | None = None,
    ) -> None:
        if not base_url:
            raise ValueError("base_url must not be empty")
        if not model:
            raise ValueError("model must not be empty")
        self.api_key_env = api_key_env
        key = api_key if api_key is not None else os.environ.get(api_key_env)
        if not key:
            raise ValueError(f"missing API key: set {api_key_env}")
        self._api_key = key
        self.base_url = base_url.rstrip("/")
        self.endpoint = (
            self.base_url
            if self.base_url.endswith("/chat/completions")
            else f"{self.base_url}/chat/completions"
        )
        self.model = model
        self.chat_template_kwargs = dict(chat_template_kwargs or {})
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout = timeout
        self.extra_body = dict(extra_body or {})

    def __repr__(self) -> str:
        return f"OpenAIChatBackend(endpoint={self.endpoint!r}, model={self.model!r})"

    def payload(self, obs_text: str) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": build_messages(obs_text),
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        if self.chat_template_kwargs:
            body["chat_template_kwargs"] = self.chat_template_kwargs
        body.update(self.extra_body)
        return body

    def _safe(self, text: str) -> str:
        return text.replace(self._api_key, "[REDACTED]")

    def reply(self, obs_text: str) -> str:
        data = json.dumps(self.payload(obs_text)).encode("utf-8")
        request = urllib.request.Request(
            self.endpoint,
            data=data,
            method="POST",
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise LLMBackendError(
                f"chat completion failed with HTTP {exc.code}: {self._safe(detail)}"
            ) from None
        except urllib.error.URLError as exc:
            raise LLMBackendError(
                f"chat completion request failed: {self._safe(str(exc.reason))}"
            ) from None
        try:
            payload = json.loads(raw)
            content = payload["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError):
            raise LLMBackendError(
                f"malformed chat completion response: {self._safe(raw[:500])}"
            ) from None
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part) for part in content
            )
        return content or ""


def create_backend(
    backend: str,
    *,
    base_model: str | None = None,
    adapter: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    api_key_env: str | None = None,
    chat_template_kwargs: Mapping[str, Any] | None = None,
    max_tokens: int = 8,
    temperature: float = 0.0,
    timeout: float = 60.0,
    device: str = "cuda",
) -> LocalTransformersBackend | OpenAIChatBackend:
    """Build a backend from CLI-style options and environment defaults."""
    template_kwargs = (
        DEFAULT_CHAT_TEMPLATE_KWARGS if chat_template_kwargs is None else dict(chat_template_kwargs)
    )
    if backend == "local":
        if not base_model:
            raise ValueError("local backend needs base_model")
        return LocalTransformersBackend(
            base_model,
            adapter,
            chat_template_kwargs=template_kwargs,
            max_new_tokens=max_tokens,
            device=device,
        )
    if backend in ("fireworks", "openai"):
        if adapter:
            raise ValueError("adapter is only supported by the local backend")
        prefix = "FIREWORKS" if backend == "fireworks" else "OPENAI"
        resolved_url = (
            base_url
            or os.environ.get(f"{prefix}_BASE_URL")
            or (FIREWORKS_BASE_URL if backend == "fireworks" else OPENAI_BASE_URL)
        )
        resolved_model = model or os.environ.get(f"{prefix}_MODEL")
        if not resolved_model:
            raise ValueError(f"{backend} backend needs --model or {prefix}_MODEL")
        resolved_key_env = api_key_env or f"{prefix}_API_KEY"
        return OpenAIChatBackend(
            resolved_url,
            resolved_model,
            api_key_env=resolved_key_env,
            chat_template_kwargs=template_kwargs,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=timeout,
        )
    raise ValueError(f"unknown backend {backend!r}: use local, fireworks or openai")
