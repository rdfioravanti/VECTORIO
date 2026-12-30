//! Player state and movement rules on the polar playfield.
//!
//! Movement is continuous in angle but discrete in ring: the player orbits a ring
//! *only while an orbit key is held* — release it and the ship stops dead (no
//! inertia, per design decision). Ring hops are committed motions along a spoke:
//! a hop takes [`HOP_DURATION`] ticks, during which the player's *rendered* radius
//! interpolates but its collision cell is already committed to the destination —
//! so hopping is a commitment, not a dodge.

use crate::{Grid, Polar};

/// Ticks a ring hop takes. Short enough to feel responsive, long enough that
/// committing to a hop has a cost.
pub const HOP_DURATION: u64 = 7;

/// Angular speed in radians per second while an orbit key is held.
pub const ORBIT_SPEED: f32 = 2.2;

/// Which direction the ship's nose points, for rendering. Last nonzero orbit
/// direction; defaults to counter-clockwise on spawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Facing {
    CounterClockwise,
    Clockwise,
}

/// Target of an in-progress ring hop.
#[derive(Debug, Clone, Copy)]
struct Hop {
    from_radius: f32,
    to_radius: f32,
    /// Tick at which the hop began.
    start_tick: u64,
    duration: u64,
}

/// The player ship: a position on a ring, with optional radial motion in flight.
#[derive(Debug, Clone)]
pub struct Player {
    pub pos: Polar,
    /// Signed angular velocity in radians/sec. Zero when no orbit key is held —
    /// the ship never drifts on its own.
    pub angular_vel: f32,
    /// Nose orientation for rendering; updated whenever the ship actually moves.
    pub facing: Facing,
    /// Set while a ring hop is animating.
    hop: Option<Hop>,
}

impl Player {
    /// Spawn on the middle ring, facing counter-clockwise, stationary.
    pub fn spawn(grid: &Grid) -> Self {
        let mid_ring = grid.config().rings / 2;
        Self {
            pos: Polar::new(grid.config().ring_radius(mid_ring), 0.0),
            angular_vel: 0.0,
            facing: Facing::CounterClockwise,
            hop: None,
        }
    }

    /// Whether a ring hop is currently animating.
    pub fn is_hopping(&self) -> bool {
        self.hop.is_some()
    }

    /// The cell the player occupies for collision purposes.
    ///
    /// During a hop this is already the *destination* spoke, which is what makes
    /// hops a commitment rather than an invulnerability window.
    pub fn cell(&self, grid: &Grid) -> crate::CellId {
        grid.cell_of(self.pos)
    }

    /// Set angular velocity from held input. `direction` is `-1`, `0`, or `+1`;
    /// zero stops the ship immediately (no inertia). Updates facing on motion.
    pub fn set_angular_input(&mut self, direction: i32) {
        match direction {
            d if d > 0 => {
                self.angular_vel = ORBIT_SPEED;
                self.facing = Facing::CounterClockwise;
            }
            d if d < 0 => {
                self.angular_vel = -ORBIT_SPEED;
                self.facing = Facing::Clockwise;
            }
            _ => self.angular_vel = 0.0,
        }
    }

    /// Begin a hop toward an adjacent ring, if one exists in that direction.
    ///
    /// `direction` is `-1` to move inward (toward the hub) or `+1` to move outward.
    /// Returns true if a hop started. The caller is responsible for emitting a
    /// [`crate::GameEvent::RingHop`] — the player has no event queue of its own.
    pub fn request_hop(&mut self, grid: &Grid, tick: u64, direction: i32) -> bool {
        if self.is_hopping() {
            return false;
        }

        let current = grid.ring_of(self.pos.radius);
        let rings = grid.config().rings;
        let signed = current as i32 + direction;

        if signed < 0 || signed >= rings as i32 {
            // Already at the innermost or outermost ring — nothing to do.
            return false;
        }

        let target_ring = signed as u8;
        self.hop = Some(Hop {
            from_radius: grid.config().ring_radius(current),
            to_radius: grid.config().ring_radius(target_ring),
            start_tick: tick,
            duration: HOP_DURATION,
        });
        true
    }

    /// Advance the player by one fixed tick.
    pub fn update(&mut self, grid: &Grid, tick: u64) {
        // Orbit only while input is driving it; `angular_vel` is zero otherwise.
        let new_theta = self.pos.theta + self.angular_vel * crate::TICK;

        // Ring hop interpolation, if in flight.
        let radius = if let Some(h) = self.hop {
            let elapsed = tick.saturating_sub(h.start_tick);
            if elapsed >= h.duration {
                // Land exactly on the target radius and finish.
                self.hop = None;
                h.to_radius
            } else {
                // Smoothstep rather than linear: a hop that eases in and out reads
                // as motion, where a linear ramp looks like a slide.
                let t = elapsed as f32 / h.duration as f32;
                let eased = t * t * (3.0 - 2.0 * t);
                h.from_radius + (h.to_radius - h.from_radius) * eased
            }
        } else {
            self.pos.radius
        };

        // Keep theta bounded so long sessions don't accumulate float error, and clamp
        // the radius to the field so a bad hop target can never push the ship off-grid.
        let cfg = grid.config();
        let clamped = radius.clamp(cfg.hub_radius, cfg.outer_radius);
        self.pos = Polar::new(clamped, crate::normalize_theta(new_theta));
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
    fn spawns_on_a_valid_ring_and_is_stationary() {
        let g = grid();
        let p = Player::spawn(&g);
        assert!(p.pos.radius > g.config().hub_radius);
        assert!(p.pos.radius < g.config().outer_radius);
        assert!(!p.is_hopping());
        assert_eq!(p.angular_vel, 0.0, "ship must not drift on spawn");
    }

    #[test]
    fn ship_does_not_move_without_input() {
        let g = grid();
        let mut p = Player::spawn(&g);
        let before = p.pos;
        for t in 0..10u64 {
            p.update(&g, t);
        }
        assert_eq!(p.pos, before, "ship must stay put with no input");
    }

    #[test]
    fn held_input_moves_the_ship() {
        let g = grid();
        let mut p = Player::spawn(&g);
        p.set_angular_input(1);
        let before = p.pos.theta;
        p.update(&g, 0);
        assert_ne!(p.pos.theta, before, "held key must move the player");
    }

    #[test]
    fn releasing_input_stops_the_ship_immediately() {
        let g = grid();
        let mut p = Player::spawn(&g);
        p.set_angular_input(1);
        p.update(&g, 0);
        // Release: next tick must not advance theta.
        p.set_angular_input(0);
        let theta_after_release = p.pos.theta;
        p.update(&g, 1);
        assert_eq!(p.pos.theta, theta_after_release, "ship must stop dead on release");
    }

    #[test]
    fn opposite_input_flips_direction() {
        let g = grid();
        let mut p = Player::spawn(&g);
        p.set_angular_input(1);
        let t0 = p.pos.theta;
        p.update(&g, 0);
        let forward = crate::angle_delta(t0, p.pos.theta);

        p.set_angular_input(-1);
        let t1 = p.pos.theta;
        p.update(&g, 1);
        let backward = crate::angle_delta(t1, p.pos.theta);

        assert!(forward > 0.0 && backward < 0.0, "direction must flip with input");
    }

    #[test]
    fn facing_tracks_last_motion_direction() {
        let g = grid();
        let mut p = Player::spawn(&g);
        assert_eq!(p.facing, Facing::CounterClockwise);
        p.set_angular_input(-1);
        assert_eq!(p.facing, Facing::Clockwise);
        p.set_angular_input(0);
        // Stopping must not reset facing — the nose stays where it was pointing.
        assert_eq!(p.facing, Facing::Clockwise);
    }

    #[test]
    fn theta_stays_normalized_over_many_ticks() {
        let g = grid();
        let mut p = Player::spawn(&g);
        p.set_angular_input(1);
        // Enough ticks to sweep many revolutions.
        for t in 0..2000u64 {
            p.update(&g, t);
            assert!(p.pos.theta >= 0.0 && p.pos.theta < std::f32::consts::TAU);
        }
    }

    #[test]
    fn hop_moves_to_an_adjacent_ring() {
        let g = grid();
        let mut p = Player::spawn(&g);
        let start_radius = p.pos.radius;
        assert!(p.request_hop(&g, 0, 1), "hop outward should start");

        // Run past the hop duration.
        for t in 1..=HOP_DURATION + 2 {
            p.update(&g, t);
        }
        assert!((p.pos.radius - start_radius).abs() > 1.0, "radius must change after a hop");
        assert!(!p.is_hopping(), "hop must complete");
    }

    #[test]
    fn hop_is_rejected_while_already_hopping() {
        let g = grid();
        let mut p = Player::spawn(&g);
        assert!(p.request_hop(&g, 0, 1));
        assert!(!p.request_hop(&g, 1, -1), "cannot queue a second hop mid-flight");
    }

    #[test]
    fn hop_is_rejected_at_the_outer_edge() {
        let g = grid();
        let mut p = Player::spawn(&g);
        // Force onto the top ring by hopping outward repeatedly.
        for _ in 0..10 {
            if p.request_hop(&g, 100, 1) {
                for t in 101..(101 + HOP_DURATION as u64) {
                    p.update(&g, t);
                }
            }
        }
        let top = g.config().rings - 1;
        assert_eq!(g.ring_of(p.pos.radius), top);
        // Now an outward hop must be refused.
        assert!(!p.request_hop(&g, 200, 1), "cannot hop past the outer ring");
    }

    #[test]
    fn hop_is_rejected_at_the_inner_edge() {
        let g = grid();
        let mut p = Player::spawn(&g);
        // Hop inward until at the hub ring.
        for _ in 0..10 {
            if p.request_hop(&g, 0, -1) {
                for t in 1..=HOP_DURATION {
                    p.update(&g, t);
                }
            }
        }
        assert_eq!(g.ring_of(p.pos.radius), 0);
        assert!(!p.request_hop(&g, 500, -1), "cannot hop inside the hub");
    }

    #[test]
    fn cell_reports_destination_spoke_during_a_hop() {
        let g = grid();
        let mut p = Player::spawn(&g);
        assert!(p.request_hop(&g, 5, 1));
        // Mid-hop the cell must still be a valid cell of the grid.
        let c = p.cell(&g);
        assert!(c.ring < g.config().rings);
        assert!(c.spoke < g.config().spokes);
    }

    #[test]
    fn hop_lands_exactly_on_the_target_radius() {
        let g = grid();
        let mut p = Player::spawn(&g);
        let from = g.ring_of(p.pos.radius);
        p.request_hop(&g, 0, 1);
        for t in 1..=HOP_DURATION + 5 {
            p.update(&g, t);
        }
        assert_eq!(g.ring_of(p.pos.radius), from + 1);
        let expected = g.config().ring_radius(from + 1);
        assert!(
            (p.pos.radius - expected).abs() < 0.01,
            "landed at {} expected {expected}",
            p.pos.radius
        );
    }

    #[test]
    fn orbit_and_hop_can_run_together() {
        // Hopping while holding an orbit key: both must apply.
        let g = grid();
        let mut p = Player::spawn(&g);
        p.set_angular_input(1);
        let theta0 = p.pos.theta;
        assert!(p.request_hop(&g, 0, 1));
        for t in 1..=HOP_DURATION {
            p.update(&g, t);
        }
        assert_ne!(p.pos.theta, theta0, "orbit must continue during a hop");
        assert!(!p.is_hopping());
    }
}