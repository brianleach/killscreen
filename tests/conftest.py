"""Without a ROM the tests use the synthetic scene's made-up Donkey Kong tables."""

import json
import os
from pathlib import Path

from killscreen import dkong_rom

SCENE = Path(__file__).parents[1] / "sim" / "dkong" / "validation" / "synthetic_scene.json"

if not os.environ.get("KILLSCREEN_ROM_PATH"):
    MADE_UP = json.loads(SCENE.read_text())["tables"]
    dkong_rom.motion_tables = lambda: MADE_UP
