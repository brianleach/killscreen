# Clean-room policy

`sim/dkong/` is an independent, headless rules engine for research on the Donkey Kong
arcade game. It is not a playable clone and is not affiliated with or endorsed by Nintendo.

Rules for every contributor and subagent:

- Write all Rust code fresh. Do not copy ROM code, disassembly listings, or code from the
  repository's Python views into this crate.
- Do not commit ROMs, BIOS files, save states, input recordings, sprite sheets, fonts, sounds,
  screen artwork, or any file derived from them.
- The barrel screen's girders and ladders are data loaded at runtime from the user's own MAME
  session. Never commit a scene pack, state dump, or trace made from the real game. Put any such
  file under gitignored `data/` or a temporary directory.
- The other three screens are not loaded: the positions of their floors, ladders, lifts, rivets
  and hammers are constants in `core/src` (`conveyor.rs`, `elevator.rs`, `rivet.rs` and the rules
  beside them) and in `validation/replay_*.py`. They were measured from the game's RAM and play
  and written in our own form.
- The game's motion tables (a spring's bounce, a fireball's bob, its way out of the drum, and where
  the lifts start) are not committed. `killscreen.dkong_rom` reads them from the user's own ROM at
  run time and the scene JSON carries them. `tests/test_dkong_rom.py` checks, when there is a ROM,
  that no tracked source file spells one of them out.
- The order of the screens in each level is in the code. It is a widely published rule of the
  game, and the ROM holds the same order as a list of 20 numbers.
- Committed tests use made-up motion tables and small scenes written for the test. The conveyor
  tests and `validation/replay_*.py` take their floors from the constants above.
- Game rules and timing facts may be implemented from public descriptions and from black-box
  observation of the game. Keep tables small and functional, and write them in our own form.
  Do not reproduce passages, tables, diagrams, or pattern charts from copyrighted material,
  and do not copy the ROM's data tables byte for byte.
- The engine is headless: no renderer, audio, sprites, title screen, or arcade ROM assets.
- Keep the MIT license and this notice with the crate.
