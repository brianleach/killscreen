"""Without a ROM the tests use the synthetic scene's made-up Donkey Kong tables."""

import json
import os
from importlib.util import find_spec
from pathlib import Path

SCENE = Path(__file__).parents[1] / "sim" / "dkong" / "validation" / "synthetic_scene.json"

# The site tests also run where the package is not installed.
if not os.environ.get("KILLSCREEN_ROM_PATH") and find_spec("killscreen"):
    from killscreen import dkong_rom

    MADE_UP = json.loads(SCENE.read_text())["tables"]
    dkong_rom.motion_tables = lambda: MADE_UP
