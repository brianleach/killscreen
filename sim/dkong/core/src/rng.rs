use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RngState {
    /// Random byte drawn by the game's per-frame and mid-frame calls.
    pub random: u8,
    /// Frame counter that counts down once per frame.
    pub frame_clock: u8,
    /// Spare-loop counter used by the game's random formula.
    pub idle_loops: u8,
}

impl RngState {
    /// One frame's automatic draw: count the frame clock down, then add the clock and
    /// spare-loop count into the random byte.
    pub fn tick_frame(&mut self) {
        self.frame_clock = self.frame_clock.wrapping_sub(1);
        self.next_random();
    }

    /// A fresh random byte without moving the frame clock.
    pub fn next_random(&mut self) -> u8 {
        self.random = self
            .random
            .wrapping_add(self.frame_clock)
            .wrapping_add(self.idle_loops);
        self.random
    }
}
