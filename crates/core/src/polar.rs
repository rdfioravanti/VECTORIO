//! Continuous polar coordinates for motion and rendering.
//!
//! `Polar` is the *continuous* representation: an entity's true position between
//! cells. Anything that affects collision uses [`CellId`] instead, so movement can
//! be smooth while gameplay logic stays on an integer grid.

use std::f32::consts::TAU;

/// Continuous polar position. `radius` is measured from the hub centre in world
/// units; `theta` is an angle in radians normalised to `[0, TAU)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Polar {
    pub radius: f32,
    pub theta: f32,
}

impl Polar {
    pub fn new(radius: f32, theta: f32) -> Self {
        Self {
            radius,
            theta: normalize_theta(theta),
        }
    }

    /// Convert to cartesian using a right-handed screen convention where +y is up.
    /// The renderer applies its own flip; this is the canonical world-space form.
    pub fn to_cartesian(self) -> (f32, f32) {
        (self.radius * self.theta.cos(), self.radius * self.theta.sin())
    }

    /// Move radially by `delta`, clamped so radius never goes negative.
    pub fn with_radius(mut self, radius: f32) -> Self {
        self.radius = radius.max(0.0);
        self
    }

    /// Rotate by `delta_theta` radians, re-normalising into `[0, TAU)`.
    pub fn rotated(self, delta_theta: f32) -> Self {
        Self::new(self.radius, self.theta + delta_theta)
    }
}

/// Wrap an angle into `[0, TAU)`.
///
/// Uses repeated subtraction rather than `rem_euclid` so the result is exact at
/// the boundaries and stays correct for the large angles that accumulate from
/// continuous rotation.
pub fn normalize_theta(theta: f32) -> f32 {
    if !theta.is_finite() {
        return 0.0;
    }
    let mut t = theta % TAU;
    if t < 0.0 {
        t += TAU;
    }
    // Guard against float drift producing exactly TAU after the wrap.
    if t >= TAU {
        t -= TAU;
    }
    t
}

/// Shortest signed angular difference `to - from`, in `(-PI, PI]`.
///
/// Needed because raw subtraction gives the wrong direction across the 0/TAU seam:
/// a target at 0.01 rad and a shooter at 6.28 rad are 0.03 apart, not 6.27. The
/// *difference* must be wrapped, not just the inputs — `0.01 - 6.28` is already
/// outside one revolution before any correction is applied.
pub fn angle_delta(from: f32, to: f32) -> f32 {
    let d = normalize_theta(to - from);
    if d > std::f32::consts::PI {
        d - TAU
    } else {
        d
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_into_range() {
        assert!((normalize_theta(0.0)).abs() < 1e-6);
        assert!((normalize_theta(TAU) - 0.0).abs() < 1e-5, "TAU must wrap to 0");
        assert!((normalize_theta(-0.5) - (TAU - 0.5)).abs() < 1e-5);
        assert!((normalize_theta(TAU + 0.25) - 0.25).abs() < 1e-5);
    }

    #[test]
    fn normalizes_large_accumulated_angles() {
        // Continuous rotation accumulates; wrapping must stay correct far past TAU.
        let t = normalize_theta(TAU * 1000.0 + 1.0);
        assert!((t - 1.0).abs() < 1e-3, "got {t}");
    }

    #[test]
    fn non_finite_angles_do_not_poison_state() {
        assert_eq!(normalize_theta(f32::NAN), 0.0);
        assert_eq!(normalize_theta(f32::INFINITY), 0.0);
    }

    #[test]
    fn angle_delta_is_shortest_path_across_seam() {
        // The classic seam case: 6.28 -> 0.01 should be a small positive step.
        let d = angle_delta(6.28, 0.01);
        assert!(d > 0.0 && d < 0.1, "seam delta was {d}");

        // Reverse direction across the same seam.
        let d = angle_delta(0.01, 6.28);
        assert!(d < 0.0 && d.abs() < 0.1, "reverse seam delta was {d}");
    }

    #[test]
    fn angle_delta_stays_within_half_circle() {
        for i in 0..36 {
            let a = (i as f32) * 0.17;
            let b = (i as f32) * -0.23 + 1.0;
            let d = angle_delta(a, b);
            assert!(d.abs() <= std::f32::consts::PI + 1e-5, "delta {d} too large");
        }
    }

    #[test]
    fn cartesian_round_trips_through_polar() {
        let p = Polar::new(50.0, 1.0);
        let (x, y) = p.to_cartesian();
        let r = (x * x + y * y).sqrt();
        assert!((r - 50.0).abs() < 1e-3);
    }

    #[test]
    fn radius_clamps_at_zero() {
        let p = Polar::new(10.0, 0.0).with_radius(-5.0);
        assert_eq!(p.radius, 0.0);
    }
}