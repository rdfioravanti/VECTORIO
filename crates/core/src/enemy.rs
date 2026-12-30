//! Enemies that spawn at the rim and creep inward along a spoke toward the hub.
//!
//! The core pressure of the game: an enemy that reaches the hub is a breach.
//! Enemies are continuous in radius but discretised into cells for collision,
//! exactly like [`crate::shot::Shot`]. Spawning is driven by the seeded [`crate::Rng`]
//! so runs stay reproducible.

use crate::polar::Polar;
use crate::{Grid, Rng};

/// Inward creep speed in world units per second. Slow enough that a spawned enemy
/// gives the player time to react, fast enough that ignoring spawns is fatal.
pub const ENEMY_SPEED: f32 = 45.0;

/// Ticks between spawn attempts at the start of a wave.
const SPAWN_INTERVAL_TICKS: u64 = 90;

/// An enemy in flight toward the hub.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Enemy {
    /// Continuous position. `theta` never changes — enemies travel along a spoke.
    pub pos: Polar,
    /// The spoke lane this enemy committed to at spawn.
    pub spoke: u16,
}

impl Enemy {
    /// Spawn an enemy at the rim on a random spoke, using `rng`.
    pub fn spawn(grid: &Grid, rng: &mut Rng) -> Self {
        let cfg = grid.config();
        // Start just outside the rim so the enemy is visible entering the field.
        let radius = cfg.outer_radius * 1.05;
        let spoke = rng.below(cfg.spokes);
        Self {
            pos: Polar::new(radius, cfg.spoke_angle_at(spoke)),
            spoke,
        }
    }

    /// Advance one fixed tick inward along its spoke.
    pub fn update(&mut self) {
        self.pos.radius -= ENEMY_SPEED * crate::TICK;
    }

    /// Whether this enemy has reached the hub — a breach.
    pub fn has_breached(&self, grid: &Grid) -> bool {
        self.pos.radius <= grid.config().hub_radius
    }

    /// The cell this enemy currently occupies, for collision checks.
    pub fn cell(&self, grid: &Grid) -> crate::CellId {
        grid.cell_of(self.pos)
    }
}

/// Spawn pacing state: when the next enemy should appear.
#[derive(Debug, Clone)]
pub struct Spawner {
    /// Tick at which the next spawn attempt fires.
    next_spawn_tick: u64,
    /// Current interval between attempts; shrinks as waves escalate.
    interval: u64,
}

impl Spawner {
    pub fn new() -> Self {
        Self {
            next_spawn_tick: SPAWN_INTERVAL_TICKS / 2,
            interval: SPAWN_INTERVAL_TICKS,
        }
    }

    /// Whether a spawn is due at `tick`, and if so consume it and return the enemy.
    ///
    /// The interval tightens by 5% per spawn down to a floor, so pressure ramps
    /// over a long run without ever becoming unplayable.
    pub fn try_spawn(&mut self, grid: &Grid, rng: &mut Rng, tick: u64) -> Option<Enemy> {
        if tick < self.next_spawn_tick {
            return None;
        }
        self.next_spawn_tick = tick + self.interval;
        // 5% tighter each time, floored at half the starting interval.
        self.interval = ((self.interval as f32 * 0.95).max(SPAWN_INTERVAL_TICKS as f32 / 2.0)) as u64;
        Some(Enemy::spawn(grid, rng))
    }
}

impl Default for Spawner {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GridConfig;

    fn grid() -> Grid {
        Grid::new(GridConfig::default())
    }

    #[test]
    fn enemy_spawns_outside_the_rim_on_a_valid_spoke() {
        let g = grid();
        let mut rng = Rng::new(42);
        let e = Enemy::spawn(&g, &mut rng);
        assert!(e.pos.radius > g.config().outer_radius, "must start outside the rim");
        assert!(e.spoke < g.config().spokes);
    }

    #[test]
    fn enemy_creeps_inward_and_eventually_breaches() {
        let g = grid();
        let mut rng = Rng::new(7);
        let mut e = Enemy::spawn(&g, &mut rng);
        let start = e.pos.radius;
        e.update();
        assert!(e.pos.radius < start, "enemy must move inward");

        let mut ticks = 0;
        while !e.has_breached(&g) && ticks < 100_000 {
            e.update();
            ticks += 1;
        }
        assert!(e.has_breached(&g), "enemy must eventually reach the hub");
    }

    #[test]
    fn enemy_keeps_its_spoke_angle() {
        let g = grid();
        let mut rng = Rng::new(1);
        let mut e = Enemy::spawn(&g, &mut rng);
        let theta0 = e.pos.theta;
        for _ in 0..50 {
            e.update();
        }
        assert!((e.pos.theta - theta0).abs() < 1e-6);
    }

    #[test]
    fn spawner_is_deterministic_for_a_seed() {
        let g = grid();
        let run = |seed: u64| -> Vec<(u64, f32)> {
            let mut rng = Rng::new(seed);
            let mut spawner = Spawner::new();
            let mut out = Vec::new();
            for tick in 0..2000u64 {
                if let Some(e) = spawner.try_spawn(&g, &mut rng, tick) {
                    out.push((tick, e.pos.theta));
                }
            }
            out
        };
        assert_eq!(run(123), run(123), "same seed must spawn identically");
        assert_ne!(run(1), run(2), "different seeds should diverge");
    }

    #[test]
    fn spawner_paces_spawns_and_escalates() {
        let g = grid();
        let mut rng = Rng::new(9);
        let mut spawner = Spawner::new();
        let mut ticks = Vec::new();
        for tick in 0..1000u64 {
            if spawner.try_spawn(&g, &mut rng, tick).is_some() {
                ticks.push(tick);
            }
        }
        assert!(ticks.len() > 5, "should spawn repeatedly over 1000 ticks");
        // Early gaps must be larger than late gaps (escalation).
        let early = ticks[1] - ticks[0];
        let late = ticks[ticks.len() - 1] - ticks[ticks.len() - 2];
        assert!(late < early, "spawn interval must tighten: early {early}, late {late}");
    }

    #[test]
    fn enemy_cell_tracks_its_radius() {
        let g = grid();
        let r = g.config().ring_radius(1);
        let e = Enemy {
            pos: Polar::new(r, g.config().spoke_angle_at(3)),
            spoke: 3,
        };
        assert_eq!(e.cell(&g).ring, 1);
        assert_eq!(e.cell(&g).spoke, 3);
    }
}