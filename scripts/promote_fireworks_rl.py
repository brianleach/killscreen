"""Promote a serverless Pac-Man RL sampler checkpoint to a Fireworks model.

Reads the run directory written by scripts/train_fireworks_rl.py, lists the
training session checkpoints, promotes the final sampler snapshot (or a named
checkpoint) to ``--output-model-id``, and writes ``promoted.json``.

List checkpoints without promoting:
  PYTHONPATH=src:/tmp/opencode/fireworks-cookbook \
      /tmp/opencode/fireworks-venv/bin/python scripts/promote_fireworks_rl.py \
      --run-dir runs/fireworks_pacman_pilot --list

Promote and release the free-tier session slot:
  PYTHONPATH=src:/tmp/opencode/fireworks-cookbook \
      /tmp/opencode/fireworks-venv/bin/python scripts/promote_fireworks_rl.py \
      --run-dir runs/fireworks_pacman_pilot \
      --output-model-id pacman-rl-pilot-1 \
      --delete-session
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from killscreen.fireworks_env import load_api_key

DEFAULT_ENV_FILE = "/home/bleach/code/insert-coin/.env"


def normalize_session_name(fw: Any, session: str) -> str:
    if session.startswith("accounts/"):
        return session
    return f"accounts/{fw.account_id}/trainingSessions/{session}"


def find_checkpoint(
    rows: list[dict[str, Any]], snapshot: str | None, name: str | None
) -> dict[str, Any]:
    if name:
        for row in rows:
            if row.get("name") == name or row.get("checkpointName") == name:
                return row
        raise SystemExit(f"checkpoint {name!r} not found in session")
    if not snapshot:
        raise SystemExit("result.json has no final_sampler_snapshot; pass --checkpoint-name")
    leaf = snapshot.split("/")[-1]
    candidates = [
        row
        for row in rows
        if (row.get("name") or row.get("checkpointName") or "").endswith(leaf)
    ]
    if not candidates:
        raise SystemExit(f"no session checkpoint matches snapshot leaf {leaf!r}")
    promotable = [row for row in candidates if row.get("promotable")]
    pool = promotable or candidates
    return max(pool, key=lambda row: row.get("createTime", ""))


def promote(args: argparse.Namespace) -> dict[str, Any] | None:
    from fireworks.training.sdk import FireworksClient, validate_output_model_id

    run_dir = Path(args.run_dir)
    result = json.loads((run_dir / "result.json").read_text())
    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    base_model = args.base_model or summary.get("base_model")
    if not base_model:
        raise SystemExit("--base-model is required when summary.json has no base_model")
    load_api_key(args.env_file)
    fw = FireworksClient(
        api_key=os.environ["FIREWORKS_API_KEY"],
        base_url=os.environ.get("FIREWORKS_BASE_URL", "https://api.fireworks.ai"),
    )
    try:
        session = result.get("training_session")
        if not session:
            raise SystemExit("result.json has no training_session")
        session = normalize_session_name(fw, session)
        rows = fw.list_training_session_checkpoints(session)
        if args.list:
            print(json.dumps(rows, indent=2))
            return None
        if not args.output_model_id:
            raise SystemExit("--output-model-id is required unless --list is used")
        errors = validate_output_model_id(args.output_model_id)
        if errors:
            raise SystemExit("\n".join(errors))
        snapshot = result.get("final_sampler_snapshot")
        row = find_checkpoint(rows, snapshot, args.checkpoint_name)
        if not row.get("promotable", False):
            raise SystemExit(f"checkpoint {row.get('name')!r} is not promotable")
        promoted = fw.promote_session_checkpoint(
            name=row["name"],
            output_model_id=args.output_model_id,
            base_model=base_model,
        )
        model = f"accounts/{fw.account_id}/models/{args.output_model_id}"
        payload = {
            "model": model,
            "output_model_id": args.output_model_id,
            "base_model": base_model,
            "checkpoint": row["name"],
            "sampler_snapshot": snapshot,
            "promote_response": promoted,
        }
        (run_dir / "promoted.json").write_text(json.dumps(payload, indent=2) + "\n")
        if args.delete_session:
            fw.delete_training_session(session)
            payload["deleted_session"] = session
        print(json.dumps(payload, indent=2))
        return payload
    finally:
        close = getattr(fw, "close", None)
        if close is not None:
            close()


def parser() -> argparse.ArgumentParser:
    out = argparse.ArgumentParser(description=__doc__)
    out.add_argument("--run-dir", required=True)
    out.add_argument("--output-model-id", default=None)
    out.add_argument("--base-model", default=None)
    out.add_argument("--checkpoint-name", default=None)
    out.add_argument("--env-file", default=DEFAULT_ENV_FILE)
    out.add_argument("--list", action="store_true")
    out.add_argument("--delete-session", action="store_true")
    return out


def main(argv: list[str] | None = None) -> dict[str, Any] | None:
    return promote(parser().parse_args(argv))


if __name__ == "__main__":
    main()
