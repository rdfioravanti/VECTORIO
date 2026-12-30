//! Discrete game events emitted by the simulation each tick.
//!
//! The sim is a pure function of (state, input): it never calls into audio or
//! effects directly. Instead it appends [`GameEvent`]s to a queue that the app
//! layer drains after `update()`. This keeps presentation concerns out of the
//! deterministic core while giving sound and juice a single source of truth.

use crate::CellId;

/// A discrete occurrence the presentation layer may react to.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GameEvent {
    /// The player fired a shot along their spoke.
    ShotFired,
    /// The player committed to a ring hop. `dir` is -1 inward, +1 outward.
    RingHop { dir: i32 },
    /// An enemy was destroyed by a shot.
    EnemyDown { cell: CellId },
    /// An enemy reached the hub.
    Breach,
    /// The player's ship was destroyed.
    PlayerDead,
}