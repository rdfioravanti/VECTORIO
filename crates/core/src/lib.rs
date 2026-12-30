//! `vectorio-core` — the deterministic simulation.
//!
//! This crate has **no** rendering or audio dependencies, by design. Everything in
//! it must run headlessly so the game can be tested and replayed without a window.
//!
//! # Model
//!
//! The playfield is `rings × spokes` polar cells. Entities carry *continuous*
//! [`Polar`] positions for motion, but collision and targeting compare discrete
//! [`CellId`]s — an integer test rather than a distance check. Movement is smooth;
//! gameplay logic stays on the grid.
//!
//! # Determinism
//!
//! Fixed [`clock::TICK`] steps, seeded [`rng::Rng`], and no wall-clock or OS
//! entropy anywhere in the simulation. The same seed and input sequence always
//! produce the same run.

pub mod clock;
pub mod enemy;
pub mod event;
pub mod game;
pub mod grid;
pub mod polar;
pub mod player;
pub mod rng;
pub mod shot;

pub use clock::{Clock, TICK};
pub use enemy::{Enemy, Spawner};
pub use event::GameEvent;
pub use game::GameState;
pub use grid::{CellId, Grid, GridConfig};
pub use polar::{angle_delta, normalize_theta, Polar};
pub use player::{Facing, Player};
pub use rng::Rng;
pub use shot::{Shot, SHOT_SPEED};