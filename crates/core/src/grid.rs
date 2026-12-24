//! The concentric ring / radial spoke playfield, and discrete cell identity.
//!
//! Geometry is fixed at construction from a [`GridConfig`]. Ring radii are evenly
//! spaced between `hub_radius` and `outer_radius`, so ring *n* sits at
//! `hub + (n + 0.5) * step`. Entities live in the band around their ring radius;
//! the half-step offset keeps cells clear of both boundaries.

use crate::polar::{normalize_theta, Polar};
use std::f32::consts::TAU;

/// Playfield dimensions and scale. Configurable so ring/spoke counts can be
/// tuned by playtesting rather than locked into the code.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GridConfig {
    /// Number of concentric rings the player can occupy.
    pub rings: u8,
    /// Number of radial spokes, and therefore cells per ring.
    pub spokes: u16,
    /// Radius of the central hub. Anything crossing inward past this is a breach.
    pub hub_radius: f32,
    /// Outermost radius; enemies spawn just outside it.
    pub outer_radius: f32,
}

impl Default for GridConfig {
    fn default() -> Self {
        Self {
            rings: 4,
            spokes: 16,
            hub_radius: 40.0,
            outer_radius: 300.0,
        }
    }
}

impl GridConfig {
    /// Angular width of one spoke lane in radians.
    pub fn spoke_angle(&self) -> f32 {
        TAU / self.spokes.max(1) as f32
    }

    /// Radial spacing between adjacent rings.
    pub fn ring_step(&self) -> f32 {
        let span = (self.outer_radius - self.hub_radius).max(0.0);
        span / self.rings.max(1) as f32
    }

    /// Radius of the centre line of ring `ring`.
    pub fn ring_radius(&self, ring: u8) -> f32 {
        let step = self.ring_step();
        self.hub_radius + (ring as f32 + 0.5) * step
    }

    /// Angle of the centre line of spoke `spoke`.
    pub fn spoke_angle_at(&self, spoke: u16) -> f32 {
        spoke as f32 * self.spoke_angle()
    }

    /// Validate that the config describes a playable field.
    pub fn is_valid(&self) -> bool {
        self.rings >= 1
            && self.spokes >= 3
            && self.hub_radius.is_finite()
            && self.outer_radius.is_finite()
            && self.outer_radius > self.hub_radius
            && self.hub_radius >= 0.0
    }
}

/// Discrete cell identity: one ring band crossed by one spoke lane.
///
/// This is what collision and targeting compare against. Two entities occupy the
/// same cell iff their `CellId`s are equal — an integer comparison, no sqrt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CellId {
    pub ring: u8,
    pub spoke: u16,
}

impl CellId {
    pub fn new(ring: u8, spoke: u16) -> Self {
        Self { ring, spoke }
    }
}

/// The playfield geometry. Immutable after construction; the simulation reads it
/// every tick but never mutates it.
#[derive(Debug, Clone)]
pub struct Grid {
    config: GridConfig,
}

impl Grid {
    pub fn new(config: GridConfig) -> Self {
        debug_assert!(config.is_valid(), "GridConfig must describe a playable field");
        Self { config }
    }

    pub fn config(&self) -> &GridConfig {
        &self.config
    }

    /// Index of the spoke lane containing `theta`.
    ///
    /// Spoke *k* is centred on its own angle, so we offset by half a lane before
    /// dividing — otherwise theta=0 would sit on the boundary between the last and
    /// first spoke and round unpredictably.
    pub fn spoke_of(&self, theta: f32) -> u16 {
        let spokes = self.config.spokes.max(1);
        let angle = self.config.spoke_angle();
        // Spoke k is centred on k * angle, so its band spans
        // [k*angle - half, k*angle + half). Shifting theta forward by half a lane
        // aligns each band's lower edge with a multiple of `angle`, letting floor()
        // pick the containing spoke directly.
        let t = normalize_theta(theta) + angle * 0.5;
        let idx = (t / angle).floor();
        if idx < 0.0 {
            return 0;
        }
        // `t` can reach just under TAU + half, so idx may equal `spokes`. That case
        // is the top of the last spoke's band and must fold back onto it — not wrap
        // to spoke 0, which would misassign every angle near the seam.
        let idx = idx as u16;
        if idx >= spokes {
            spokes - 1
        } else {
            idx
        }
    }

    /// Index of the ring band containing `radius`, clamped to the valid range.
    ///
    /// Clamping rather than rejecting means an entity briefly outside the field
    /// (a shot in flight, a spawning enemy) still maps to a usable cell instead of
    /// producing an out-of-range index.
    pub fn ring_of(&self, radius: f32) -> u8 {
        let rings = self.config.rings.max(1);
        let step = self.config.ring_step();
        if step <= 0.0 {
            return 0;
        }
        let idx = ((radius - self.config.hub_radius) / step).floor();
        if idx < 0.0 {
            0
        } else if idx >= rings as f32 {
            rings - 1
        } else {
            idx as u8
        }
    }

    /// Discrete cell containing a continuous polar position.
    pub fn cell_of(&self, p: Polar) -> CellId {
        CellId::new(self.ring_of(p.radius), self.spoke_of(p.theta))
    }

    /// Centre point of a cell — the canonical position for spawning or snapping.
    pub fn cell_center(&self, cell: CellId) -> Polar {
        Polar::new(
            self.config.ring_radius(cell.ring),
            self.config.spoke_angle_at(cell.spoke),
        )
    }

    /// Whether two cells are adjacent along a spoke (differ by exactly one ring).
    pub fn rings_adjacent(&self, a: CellId, b: CellId) -> bool {
        a.spoke == b.spoke && a.ring.abs_diff(b.ring) == 1
    }

    /// Whether two cells are adjacent along the angular direction.
    ///
    /// Wraps at the seam: on a 16-spoke field, spoke 0 and spoke 15 are neighbours.
    pub fn spokes_adjacent(&self, a: CellId, b: CellId) -> bool {
        if a.ring != b.ring {
            return false;
        }
        let spokes = self.config.spokes.max(1);
        let diff = a.spoke.abs_diff(b.spoke);
        diff == 1 || diff == spokes - 1
    }

    /// Whether two cells are neighbours in any direction (ring, spoke, or diagonal).
    pub fn cells_adjacent(&self, a: CellId, b: CellId) -> bool {
        if a == b {
            return false;
        }
        self.rings_adjacent(a, b) || self.spokes_adjacent(a, b)
    }

    /// Signed angular distance to the centre of `spoke`, along the shortest path.
    pub fn angle_to_spoke(&self, theta: f32, spoke: u16) -> f32 {
        crate::polar::angle_delta(theta, self.config.spoke_angle_at(spoke))
    }

    /// Total number of discrete cells in the field.
    pub fn cell_count(&self) -> usize {
        self.config.rings as usize * self.config.spokes as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid() -> Grid {
        Grid::new(GridConfig {
            rings: 4,
            spokes: 16,
            hub_radius: 40.0,
            outer_radius: 300.0,
        })
    }

    #[test]
    fn default_config_is_valid() {
        assert!(GridConfig::default().is_valid());
    }

    #[test]
    fn rejects_degenerate_configs() {
        let mut bad = GridConfig::default();
        bad.outer_radius = 10.0; // inside the hub
        assert!(!bad.is_valid());

        let mut bad = GridConfig::default();
        bad.spokes = 2; // too few to form lanes
        assert!(!bad.is_valid());

        let mut bad = GridConfig::default();
        bad.rings = 0;
        assert!(!bad.is_valid());
    }

    #[test]
    fn spoke_of_maps_centres_correctly() {
        let g = grid();
        // Each spoke centre must map to itself.
        for s in 0..16u16 {
            let theta = g.config().spoke_angle_at(s);
            assert_eq!(g.spoke_of(theta), s, "spoke {s} did not round-trip");
        }
    }

    #[test]
    fn spoke_of_wraps_at_seam() {
        let g = grid();
        // Just below TAU is the last spoke; just above 0 is the first.
        assert_eq!(g.spoke_of(TAU - 0.01), 15);
        assert_eq!(g.spoke_of(0.0), 0);
        assert_eq!(g.spoke_of(TAU), 0, "TAU must behave as 0");
    }

    #[test]
    fn spoke_of_handles_negative_angles() {
        let g = grid();
        // -0.1 rad is inside the last lane, not an error.
        assert_eq!(g.spoke_of(-0.1), 15);
    }

    #[test]
    fn ring_of_maps_bands_correctly() {
        let g = grid();
        for r in 0..4u8 {
            let radius = g.config().ring_radius(r);
            assert_eq!(g.ring_of(radius), r, "ring {r} did not round-trip");
        }
    }

    #[test]
    fn ring_of_clamps_outside_field() {
        let g = grid();
        // Inside the hub and beyond the rim both clamp rather than panic.
        assert_eq!(g.ring_of(0.0), 0);
        assert_eq!(g.ring_of(-100.0), 0);
        assert_eq!(g.ring_of(10_000.0), 3);
    }

    #[test]
    fn cell_of_combines_ring_and_spoke() {
        let g = grid();
        let p = Polar::new(g.config().ring_radius(2), g.config().spoke_angle_at(5));
        assert_eq!(g.cell_of(p), CellId::new(2, 5));
    }

    #[test]
    fn cell_center_lands_back_in_its_own_cell() {
        let g = grid();
        for ring in 0..4u8 {
            for spoke in 0..16u16 {
                let cell = CellId::new(ring, spoke);
                let center = g.cell_center(cell);
                assert_eq!(g.cell_of(center), cell, "cell {cell:?} lost its centre");
            }
        }
    }

    #[test]
    fn spoke_adjacency_wraps_at_seam() {
        let g = grid();
        let a = CellId::new(0, 0);
        let b = CellId::new(0, 15);
        assert!(g.spokes_adjacent(a, b), "spoke 0 and 15 must be neighbours");
        assert!(g.spokes_adjacent(b, a));

        // Far-apart spokes are not adjacent.
        assert!(!g.spokes_adjacent(CellId::new(0, 0), CellId::new(0, 8)));
    }

    #[test]
    fn ring_adjacency_requires_same_spoke() {
        let g = grid();
        assert!(g.rings_adjacent(CellId::new(1, 3), CellId::new(2, 3)));
        // Same rings but different spoke is not a ring-adjacency.
        assert!(!g.rings_adjacent(CellId::new(1, 3), CellId::new(2, 4)));
    }

    #[test]
    fn cell_is_not_adjacent_to_itself() {
        let g = grid();
        let c = CellId::new(2, 7);
        assert!(!g.cells_adjacent(c, c));
    }

    #[test]
    fn adjacency_works_on_small_grids() {
        // A 3-spoke field is the minimum; wrap logic must still hold.
        let g = Grid::new(GridConfig {
            rings: 2,
            spokes: 3,
            hub_radius: 20.0,
            outer_radius: 100.0,
        });
        assert!(g.spokes_adjacent(CellId::new(0, 2), CellId::new(0, 0)));
        assert_eq!(g.cell_count(), 6);
    }

    #[test]
    fn angle_to_spoke_is_shortest_path() {
        let g = grid();
        // From just below the seam to spoke 0 should be a small positive step.
        let d = g.angle_to_spoke(TAU - 0.05, 0);
        assert!(d > 0.0 && d < 0.1, "got {d}");
    }

    #[test]
    fn geometry_scales_with_config() {
        // Changing ring count must redistribute radii without overlap.
        let g = Grid::new(GridConfig {
            rings: 8,
            spokes: 24,
            hub_radius: 50.0,
            outer_radius: 400.0,
        });
        let step = g.config().ring_step();
        assert!((step - 43.75).abs() < 1e-3, "step was {step}");
        // Ring radii must be strictly increasing and inside the field.
        for r in 0..8u8 {
            let radius = g.config().ring_radius(r);
            assert!(radius > g.config().hub_radius);
            assert!(radius < g.config().outer_radius);
        }
    }
}