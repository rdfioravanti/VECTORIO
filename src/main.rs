//! `vectorio` — binary entry point.
//!
//! Increment 1 is headless: this exercises the core simulation with no window,
//! so the foundation can be verified before any rendering exists.

use vectorio_core::{Clock, Grid, GridConfig, Polar, TICK};

fn main() {
    let config = GridConfig::default();
    println!("VECTORIO — increment 1 (headless core)");
    println!("  rings x spokes : {} x {}", config.rings, config.spokes);
    println!("  hub / outer    : {:.0} / {:.0}", config.hub_radius, config.outer_radius);
    println!("  ring step      : {:.2}", config.ring_step());
    println!("  total cells    : {}", Grid::new(config).cell_count());

    // Demonstrate the fixed-timestep loop and polar motion without a renderer.
    let grid = Grid::new(config);
    let mut clock = Clock::new();
    let mut player = Polar::new(grid.config().ring_radius(1), 0.0);
    const ORBIT_SPEED: f32 = 1.5; // rad/s

    println!("\n  simulating {} ticks at {:.0}Hz...", 180, 1.0 / TICK);
    for _ in 0..180 {
        clock.advance(TICK);
        player = player.rotated(ORBIT_SPEED * TICK);
    }

    println!("  after 3s: theta={:.3} radius={:.1}", player.theta, player.radius);
    println!("  cell    : {:?}", grid.cell_of(player));
    println!("\nOK — core simulation runs headlessly.");
}