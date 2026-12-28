# Known limitations

- **The learned agent is far from the kill screen.** In its final test the best learned Pac-Man
  agent cleared level 2 in 95 of 100 games, level 5 in 40 and level 7 in 5, and none cleared
  level 8. In 300 practice games 9 did, and ended on level 9. Level 256 takes 255 of them. On
  December 28, 2026, the model-based planner in the headless simulator reached level 256 under
  sticky actions 0.25, validated in live MAME, but 235-board runs are not guaranteed on every
  seed and continued play on the corrupted level-256 board is not frame-exact.
- **Parts of it only fit Pac-Man and Ms. Pac-Man.** The environment, screen views, rewards
  and PPO work from any game file. The maze view, text view and planner need a tilemap maze
  with dots and ghosts, and use Pac-Man's field names.
- **Greedy vs sampled policy.** Early checkpoints had a degenerate greedy policy
  (always `noop`); the gate evaluates greedy play, so soft policies look worse
  than they sample. The current champion is not degenerate, but the effect is
  worth watching.
- **Older gates compared single games.** Pac-Man reports for `ppo_pixels_ram*`
  ran with no randomness, so a lucky route could win or keep a promotion. The
  gate now plays with sticky actions and start delays on, so each seed is a
  different game.
- **Donkey Kong runs are not fully repeatable.** With all randomness off the seed
  should not matter, but episode length still varies. In Donkey Kong Jr.,
  Centipede and Ms. Pac-Man a seed often plays differently after a reset too, and a Q*bert
  seed can differ slightly. The same seeds in the same order in a new process repeat exactly.
- **Recordings do not cover the trackball.** `import_recordings.py` cannot read Centipede games,
  and `eval_policy.py --record` refuses them.
- **Vector scaling is limited by AsyncVectorEnv IPC**, not by MAME.
- **MAME version pinning.** The Lua API is not stable across MAME releases; the
  bridge is verified on 0.289.
- **Flywheel's gate metric is action agreement, not gameplay.** The per-row
  command scorer cannot run an episode; `scripts/gameplay_eval.py` is the
  gameplay number.
- **One-player, default DIP switches only.** Pac-Man lives (3), bonus life
  (10,000), and level timings assume MAME defaults.
- **Pac-Man RAM map** is verified on the `pacman` set on MAME 0.289; the
  `puckman` parent set should behave identically but was not tested separately.
