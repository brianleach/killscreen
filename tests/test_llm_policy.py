import json
import os
import subprocess
import sys
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from killscreen.llm_policy import (
    LLMBackendError,
    LLMPolicy,
    LocalTransformersBackend,
    OpenAIChatBackend,
    build_messages,
    chat_prompt,
    create_backend,
)

ROOT = Path(__file__).resolve().parents[1]


class _FakeTokenizer:
    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return "<prompt>"


def test_build_messages_and_local_prompt_match_training_format():
    obs = "maze:\n...\nstatus: pacman=(1,2) score=0"
    assert build_messages(obs) == [{"role": "user", "content": obs}]

    tokenizer = _FakeTokenizer()
    assert chat_prompt(tokenizer, obs, {"enable_thinking": False}) == "<prompt>"
    messages, kwargs = tokenizer.calls[0]
    assert messages == [{"role": "user", "content": obs}]
    assert kwargs == {
        "tokenize": False,
        "add_generation_prompt": True,
        "enable_thinking": False,
    }

    backend = LocalTransformersBackend(
        "base",
        None,
        chat_template_kwargs={"enable_thinking": False},
        model=object(),
        tokenizer=tokenizer,
    )
    assert backend.prompt(obs) == "<prompt>"
    assert tokenizer.calls[-1] == (messages, kwargs)


def test_llm_policy_parses_actions_and_counts_invalid_fallback():
    actions = ["noop", "up", "down", "left", "right"]
    replies = iter(["right", "  The best action is up. ", "dance", ""])
    policy = LLMPolicy(lambda obs: next(replies), actions)
    assert [policy("x") for _ in range(4)] == [4, 1, 0, 0]
    assert policy.steps == 4
    assert policy.invalid == 2
    assert policy.stats == {"steps": 4, "invalid": 2}

    no_noop = LLMPolicy(lambda obs: "not an action", ["up", "left"])
    assert no_noop("x") == 0
    assert no_noop.invalid == 1


@contextmanager
def _chat_server(response_fn):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length))
            request = {
                "path": self.path,
                "headers": {key.lower(): value for key, value in self.headers.items()},
                "body": body,
            }
            requests.append(request)
            status, payload = response_fn(request)
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_openai_backend_posts_chat_completion_and_parses_reply(monkeypatch):
    monkeypatch.setenv("FIREWORKS_API_KEY", "env-secret")
    response = {"choices": [{"message": {"content": " right "}}]}
    with _chat_server(lambda request: (200, response)) as (base_url, requests):
        backend = OpenAIChatBackend(
            base_url,
            "test-model",
            api_key_env="FIREWORKS_API_KEY",
            chat_template_kwargs={"enable_thinking": False},
            max_tokens=4,
        )
        reply = backend.reply("maze:\n...\nstatus: score=0")

    assert reply == " right "
    assert len(requests) == 1
    request = requests[0]
    assert request["path"] == "/v1/chat/completions"
    assert request["headers"]["authorization"] == "Bearer env-secret"
    assert request["body"] == {
        "model": "test-model",
        "messages": [{"role": "user", "content": "maze:\n...\nstatus: score=0"}],
        "max_tokens": 4,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def test_openai_backend_errors_do_not_print_the_api_key():
    monkeypatch_key = "super-secret-key"

    def fail(request):
        return 401, {"error": f"bad key {request['headers']['authorization']}"}

    with _chat_server(fail) as (base_url, _):
        backend = OpenAIChatBackend(base_url, "test-model", api_key=monkeypatch_key)
        assert monkeypatch_key not in repr(backend)
        with pytest.raises(LLMBackendError) as exc:
            backend.reply("x")
    message = str(exc.value)
    assert "HTTP 401" in message
    assert monkeypatch_key not in message
    assert "[REDACTED]" in message


def test_openai_backend_requires_key_from_named_env(monkeypatch):
    monkeypatch.delenv("FIREWORKS_API_KEY", raising=False)
    with pytest.raises(ValueError, match="FIREWORKS_API_KEY"):
        OpenAIChatBackend("http://127.0.0.1:1/v1", "model", api_key_env="FIREWORKS_API_KEY")


def test_create_backend_selects_local_fireworks_and_openai(monkeypatch):
    calls = {}

    class FakeLocal:
        def __init__(self, base_model, adapter, **kwargs):
            calls.update(
                base_model=base_model,
                adapter=adapter,
                **kwargs,
            )

    monkeypatch.setattr("killscreen.llm_policy.LocalTransformersBackend", FakeLocal)
    local = create_backend(
        "local",
        base_model="base",
        adapter="adapter",
        chat_template_kwargs={"enable_thinking": False},
        max_tokens=4,
        device="cpu",
    )
    assert isinstance(local, FakeLocal)
    assert calls == {
        "base_model": "base",
        "adapter": "adapter",
        "chat_template_kwargs": {"enable_thinking": False},
        "max_new_tokens": 4,
        "device": "cpu",
    }

    monkeypatch.setenv("FIREWORKS_API_KEY", "secret")
    fireworks = create_backend(
        "fireworks",
        model="accounts/fireworks/models/test",
        base_url="https://example.test/v1",
    )
    assert isinstance(fireworks, OpenAIChatBackend)
    assert fireworks.endpoint == "https://example.test/v1/chat/completions"
    assert fireworks.model == "accounts/fireworks/models/test"
    assert fireworks.chat_template_kwargs == {"enable_thinking": False}
    assert "secret" not in repr(fireworks)

    default_url = create_backend("fireworks", model="m")
    assert default_url.endpoint == "https://api.fireworks.ai/inference/v1/chat/completions"

    full_url = create_backend("fireworks", model="m", base_url="http://host/v1/chat/completions")
    assert full_url.endpoint == "http://host/v1/chat/completions"

    monkeypatch.setenv("FIREWORKS_MODEL", "env-model")
    from_env = create_backend("fireworks", base_url="http://host/v1")
    assert from_env.model == "env-model"

    monkeypatch.delenv("FIREWORKS_MODEL", raising=False)
    with pytest.raises(ValueError, match="FIREWORKS_MODEL"):
        create_backend("fireworks", base_url="http://host/v1")
    with pytest.raises(ValueError, match="adapter"):
        create_backend("fireworks", model="m", adapter="a", base_url="http://host/v1")

    monkeypatch.setenv("OPENAI_API_KEY", "openai-secret")
    openai = create_backend("openai", model="gpt-test", base_url="http://host/v1")
    assert isinstance(openai, OpenAIChatBackend)
    assert openai.endpoint == "http://host/v1/chat/completions"

    with pytest.raises(ValueError, match="unknown backend"):
        create_backend("bogus")


def test_local_backend_reply_slices_generated_tokens():
    torch = pytest.importorskip("torch")

    class Batch(dict):
        def to(self, device):
            self.device = device
            return self

    class Tokenizer(_FakeTokenizer):
        pad_token_id = 0
        eos_token_id = 0

        def __call__(self, prompt, return_tensors, add_special_tokens):
            assert (prompt, return_tensors, add_special_tokens) == ("<prompt>", "pt", False)
            return Batch(input_ids=torch.tensor([[1, 2, 3]]))

        def decode(self, ids, skip_special_tokens):
            assert ids.tolist() == [9, 10]
            assert skip_special_tokens is True
            return " right "

    class Model:
        device = "cpu"

        def generate(self, **kwargs):
            assert kwargs["max_new_tokens"] == 8
            assert kwargs["do_sample"] is False
            assert kwargs["pad_token_id"] == 0
            input_ids = kwargs["input_ids"]
            return torch.cat([input_ids, torch.tensor([[9, 10]])], dim=1)

    tokenizer = Tokenizer()
    backend = LocalTransformersBackend(
        "base",
        None,
        chat_template_kwargs={"enable_thinking": False},
        max_new_tokens=8,
        device="cpu",
        model=Model(),
        tokenizer=tokenizer,
    )
    assert backend.reply("obs") == " right "
    messages, kwargs = tokenizer.calls[0]
    assert messages == [{"role": "user", "content": "obs"}]
    assert kwargs == {
        "tokenize": False,
        "add_generation_prompt": True,
        "enable_thinking": False,
    }


def test_gameplay_eval_cli_help_works_without_loading_a_model():
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "gameplay_eval.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    assert "--backend" in proc.stdout
    assert "fireworks" in proc.stdout
