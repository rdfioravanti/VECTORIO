//! Fixed-timestep accumulator driving the simulation.
//!
//! The sim advances in exact [`TICK`] increments regardless of frame rate, so
//! behaviour is identical on a 30Hz laptop and a 240Hz monitor. Rendering may run
//! at any rate; it reads state the sim has already committed.

/// Simulation timestep: 60Hz.
pub const TICK: f32 = 1.0 / 60.0;

/// Cap on accumulated time per frame, to avoid a "spiral of death" where a long
/// stall queues so many catch-up ticks that the next frame stalls again.
const MAX_CATCHUP_TICKS: u32 = 5;

/// Accumulates real elapsed time and hands out whole simulation ticks.
#[derive(Debug, Clone)]
pub struct Clock {
    accumulator: f32,
    /// Total ticks consumed since start — the sim's notion of "now".
    pub tick: u64,
}

impl Default for Clock {
    fn default() -> Self {
        Self {
            accumulator: 0.0,
            tick: 0,
        }
    }
}

impl Clock {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed `elapsed` seconds of real time; returns how many ticks to run.
    ///
    /// Non-finite or negative input is treated as zero elapsed, so a bad frame
    /// timestamp from the platform layer cannot corrupt the schedule.
    pub fn advance(&mut self, elapsed: f32) -> u32 {
        if !elapsed.is_finite() || elapsed <= 0.0 {
            return 0;
        }

        // Clamp the *incoming* frame time, not the tick count. A long stall (window
        // drag, breakpoint, GC pause) would otherwise queue hundreds of catch-up
        // ticks and slow the game down permanently. Capping here bounds the backlog
        // at its source while leaving normal bursts — a 60Hz frame, or a legitimate
        // low-FPS frame — completely unaffected.
        let max_frame = TICK * MAX_CATCHUP_TICKS as f32;
        let elapsed = elapsed.min(max_frame);

        self.accumulator += elapsed;

        let mut ticks = 0u32;
        while self.accumulator >= TICK {
            self.accumulator -= TICK;
            self.tick += 1;
            ticks += 1;
        }
        ticks
    }

    /// Interpolation factor in `[0, 1)` for smoothing rendering between ticks.
    ///
    /// Lets the renderer draw positions *between* fixed steps without the sim ever
    /// seeing a fractional tick. Optional — the sim stays authoritative either way.
    pub fn alpha(&self) -> f32 {
        self.accumulator / TICK
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steady_frames_produce_sixty_ticks_per_second() {
        let mut c = Clock::new();
        // The realistic case: 60 frames a second, each one tick long. Over one
        // simulated second the tick counter must advance exactly 60.
        for _ in 0..60 {
            assert_eq!(c.advance(TICK), 1);
        }
        assert_eq!(c.tick, 60);
    }

    #[test]
    fn low_frame_rate_still_advances_correctly() {
        let mut c = Clock::new();
        // 30fps: each frame carries two ticks. Total over one second must still be 60.
        for _ in 0..30 {
            assert_eq!(c.advance(TICK * 2.0), 2);
        }
        assert_eq!(c.tick, 60);
    }

    #[test]
    fn sub_tick_time_accumulates_rather_than_vanishing() {
        let mut c = Clock::new();
        // Half a tick per frame: the first tick fires once 2 halves have banked up,
        // then every 2 frames thereafter. Nothing may be dropped.
        assert_eq!(c.advance(TICK * 0.5), 0);
        assert_eq!(c.advance(TICK * 0.5), 1, "two halves make one tick");
        assert_eq!(c.advance(TICK * 0.5), 0);
        assert_eq!(c.advance(TICK * 0.5), 1);
        assert_eq!(c.tick, 2);
    }

    #[test]
    fn fractional_frames_produce_expected_totals() {
        let mut c = Clock::new();
        // 120 frames of half a tick each == exactly 60 ticks.
        for _ in 0..120 {
            c.advance(TICK * 0.5);
        }
        assert_eq!(c.tick, 60);
    }

    #[test]
    fn catchup_is_capped_to_prevent_stall_spiral() {
        let mut c = Clock::new();
        // A huge stall (10 seconds) must not queue 600 ticks.
        let n = c.advance(10.0);
        assert_eq!(n, MAX_CATCHUP_TICKS);
        assert!(c.tick <= MAX_CATCHUP_TICKS as u64);
    }

    #[test]
    fn backlog_does_not_carry_indefinitely() {
        let mut c = Clock::new();
        c.advance(10.0); // capped
        // Next frame should resume at normal speed, not re-fire the whole backlog.
        let n = c.advance(TICK);
        assert_eq!(n, 1);
    }

    #[test]
    fn invalid_elapsed_is_ignored() {
        let mut c = Clock::new();
        assert_eq!(c.advance(f32::NAN), 0);
        assert_eq!(c.advance(f32::INFINITY), 0);
        assert_eq!(c.advance(-1.0), 0);
        assert_eq!(c.tick, 0);
    }

    #[test]
    fn alpha_stays_in_unit_range() {
        let mut c = Clock::new();
        for _ in 0..50 {
            c.advance(TICK * 0.3);
            let a = c.alpha();
            assert!((0.0..1.0).contains(&a), "alpha out of range: {a}");
        }
    }

    #[test]
    fn tick_counter_is_monotonic() {
        let mut c = Clock::new();
        let mut last = 0u64;
        for _ in 0..200 {
            c.advance(TICK);
            assert!(c.tick > last);
            last = c.tick;
        }
    }
}