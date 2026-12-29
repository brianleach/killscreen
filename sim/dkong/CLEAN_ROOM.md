# Clean-room policy

`sim/dkong/` is an independent, headless rules engine for research on the Donkey Kong
arcade game. It is not a playable clone and is not affiliated with or endorsed by Nintendo.

Rules for every contributor and subagent:

- Write all Rust code fresh. Do not copy ROM code, disassembly listings, or code from the
  repository's Python views into this crate.
- Do not commit ROMs, BIOS files, save states, input recordings, sprite sheets, fonts, sounds,
  screen artwork, or any file derived from them.
- Real screen geometry and states are data loaded at runtime from the user's own MAME session.
  Never commit a scene pack, state dump, or trace made from the real game. Put any such file
  under gitignored `data/` or a temporary directory.
- Committed tests use small synthetic scenes written for the test. No real screen layout in
  tests or fixtures.
- Game rules and timing facts may be implemented from public descriptions and from black-box
  observation of the game. Keep tables small and functional, and write them in our own form.
  Do not reproduce passages, tables, diagrams, or pattern charts from copyrighted material,
  and do not copy the ROM's data tables byte for byte.
- The engine is headless: no renderer, audio, sprites, title screen, or arcade ROM assets.
- Keep the MIT license and this notice with the crate.
