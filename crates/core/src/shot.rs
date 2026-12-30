//! Projectiles that travel radially outward (or inward) along a spoke lane.
//!
//! A shot is *continuous* in radius but discretised into cells for collision: it
//! occupies `grid.cell_of(pos)` each tick, so a hit is an integer comparison with
//! no sqrt. Shots are owned by the simulation, never rendered directly — the app
//! layer turns them into line segments.

use crate::polar::{normalize_theta, Polar};
use crate::Grid;

/// Speed of a shot in world units per second. Fast enough to cross the field in
/// well under a second, slow enough that leading a target is a skill.
pub const SHOT_SPEED: f32 = 900.0;

/// A single projectile in flight.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shot {
    /// Continuous position. `theta` never changes — shots travel along a spoke.
    pub pos: Polar,
    /// `+1` travelling outward toward the rim, `-1` inward toward the hub.
    pub direction: i32,
}

impl Shot {
    /// Spawn a shot at `origin` heading in `direction` (outward or inward).
    pub fn new(origin: Polar, direction: i32) -> Self {
        Self {
            pos: Polar::new(origin.radius, normalize_theta(origin.theta)),
            direction: if direction < 0 { -1 } else { 1 },
        }
    }

    /// Advance one fixed tick along its spoke.
    pub fn update(&mut self) {
        let dr = SHOT_SPEED * crate::TICK * self.direction as f32;
        self.pos.radius += dr;
    }

    /// Whether the shot has left the field (past the rim or into the hub).
    ///
    /// Shots are culled just beyond the playable band so a shot fired at the very
    /// edge doesn't linger on-screen for a frame after it should be gone.
    pub fn is_expired(&self, grid: &Grid) -> bool {
        let cfg = grid.config();
        self.pos.radius < cfg.hub_radius * 0.5 || self.pos.radius > cfg.outer_radius * 1.1
    }

    /// The cell this shot currently occupies, for collision checks.
    pub fn cell(&self, grid: &Grid) -> crate::CellId {
        grid.cell_of(self.pos)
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
    fn shot_travels_outward_and_expires_past_the_rim() {
        let g = grid();
        let mut s = Shot::new(Polar::new(100.0, 0.5), 1);
        let start = s.pos.radius;
        s.update();
        assert!(s.pos.radius > start, "outward shot must grow in radius");

        // Run until expired; must terminate, not loop forever.
        let mut ticks = 0;
        while !s.is_expired(&g) && ticks < 10_000 {
            s.update();
            ticks += 1;
        }
        assert!(s.is_expired(&g), "shot must eventually expire");
    }

    #[test]
    fn shot_travels_inward_and_expires_into_the_hub() {
        let g = grid();
        let mut s = Shot::new(Polar::new(200.0, 1.0), -1);
        let mut ticks = 0;
        while !s.is_expired(&g) && ticks < 10_000 {
            s.update();
            ticks += 1;
        }
        assert!(s.pos.radius < g.config().hub_radius, "inward shot must reach the hub");
    }

    #[test]
    fn shot_keeps_its_spoke_angle() {
        let mut s = Shot::new(Polar::new(100.0, 2.0), 1);
        for _ in 0..50 {
            s.update();
        }
        assert!((s.pos.theta - 2.0).abs() < 1e-6, "theta must not drift");
    }

    #[test]
    fn shot_cell_tracks_its_radius() {
        let g = grid();
        // A shot at ring 2's radius must report ring 2.
        let r = g.config().ring_radius(2);
        let s = Shot::new(Polar::new(r, g.config().spoke_angle_at(7)), 1);
        let c = s.cell(&g);
        assert_eq!(c.ring, 2);
        assert_eq!(c.spoke, 7);
    }

    #[test]
    fn negative_direction_is_normalised_to_inward() {
        let s = Shot::new(Polar::new(100.0, 0.0), -5);
        assert_eq!(s.direction, -1, "any negative direction means inward");
    }
}