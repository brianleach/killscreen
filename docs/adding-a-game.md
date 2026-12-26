# Adding a new game

1. Put the ROM set in `$KILLSCREEN_ROM_PATH` (parent set too if the game is a
   clone). Check `mame -version` and read the Lua docs for that version.
2. Discover the machine through the bridge: list `manager.machine.ioport.ports`
   fields and `manager.machine.screens` dimensions/rotation (see
   `CLAUDE.md` for the 0.289 API notes).
3. Find the RAM map. Cross-check public disassembly notes if they exist, then
   verify every address empirically through `MameBridge` (watch values change
   during play, e.g. with a small bot script). Record encoding (binary/BCD, byte
   order, complement) and evidence.
4. Write `games/<name>.toml`: `[game]` (set, `screen_rotation`, `level_offset`
   for 0- vs 1-based level RAM), `[start]` sequence, `[inputs]`, `[[actions]]`,
   `[ram]` fields, `[[ram_records]]` for strided record arrays (barrels,
   fireballs), `[[ghosts]]` (if any), `[reward]` (score/dot/ghost/death/level
   terms, `dot_distance_scale` (paid per tile closer to the nearest dot, needs
   `[text]`), plus optional potential-based shaping via `potential_field` and
   `potential_scale`), `[[done]]`, and `[text]` for LLM distillation.
   `[[blank_roms]]` stands in for a device ROM nobody can supply, if the game runs without
   it. If the random start delay changes nothing after the start press,
   `[start].delay_before_start = true` spends it before.
   For a trackball or dial, `[axes]` names its field and an action's `axes = { roll_x = 4 }`
   turns it by that many counts before every frame.
   A RAM field can also have `mask` (picks bits out of a status byte), `add` (a number added
   before wrapping at the field's size, for a counter that ends at 0xFF) and `complement`
   (what to subtract the value from: a number, or a table `{ field, values, repeat }` that
   looks it up by another field). `{ sum = [...] }` adds up fields, each with an optional
   `weight`. `[counters]` adds state the game does not keep: how often a condition has become
   true. `[[broken]]` is like `[[done]]` for a machine that has stopped running the game: the
   step that sees it is thrown away, and the episode ends on the step before with no reward.
   `killscreen.game.load_game` validates it.
5. Add tests: loader validation, a live integration test that decodes the start
   state (see `tests/test_pacman_def.py`), and a text render test.
6. Run `scripts/smoke_random.py`-style checks, `scripts/check_reward.py --game <name>`, then
   `scripts/train_ppo.py --game <name>`.
7. Add the game to the results site: a page in `docs/`, a card on `docs/index.html` and a
   link in the navigation of every page (see "Results site" in `CLAUDE.md`).

Everything game-specific should be data in the TOML. If the format or core
falls short, fix the format instead of special-casing the game.
