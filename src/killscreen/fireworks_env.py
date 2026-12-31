"""Lightweight helpers shared by the Fireworks runner scripts.

Kept free of gymnasium, numpy and simulator imports so promotion and key
loading work in the Fireworks-only virtual environment.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def load_api_key(
    env_file: str | Path | None = None, env_var: str = "FIREWORKS_API_KEY"
) -> str:
    """Read the API key from the environment or an env file without printing it."""
    existing = os.environ.get(env_var)
    if existing and existing.strip():
        return existing.strip()
    if env_file is not None:
        path = Path(env_file)
        if path.is_file():
            for raw_line in path.read_text().splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[len("export ") :].strip()
                if "=" not in line:
                    continue
                name, value = line.split("=", 1)
                if name.strip() != env_var:
                    continue
                value = value.strip().strip('"').strip("'")
                if value:
                    os.environ[env_var] = value
                    return value
    looked = f" and not in {env_file}" if env_file else ""
    raise RuntimeError(f"{env_var} is not set{looked}. Set it, or pass --env-file PATH.")


def append_extra_site_packages() -> None:
    """Append KILLSCREEN_SITE_PACKAGES entries after the active environment.

    This lets the Fireworks venv reuse the compiled killscreen_sim extension and
    gymnasium from the project venv without shadowing Fireworks, torch or
    transformers.
    """
    extra = os.environ.get("KILLSCREEN_SITE_PACKAGES")
    if not extra:
        return
    for part in extra.split(os.pathsep):
        if part and part not in sys.path:
            sys.path.append(part)
