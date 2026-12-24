//! `vectorio-audio` — procedural synth sound effects.
//!
//! Stub for the vertical slice. The intended shape is a lock-free event queue:
//! the simulation pushes discrete game events, and the audio callback thread
//! drains them into synthesised PCM. The callback cannot block or allocate, so
//! events must never be handled directly from the sim thread.

// The core dependency lands with increment 4, when game events become sound cues.
use vectorio_core as _;

/// Discrete game events that produce sound.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SoundEvent {
    /// Player fired a shot down a lane.
    Shot,
    /// Player hopped between rings along a spoke.
    RingHop,
    /// An enemy was destroyed.
    EnemyDown,
    /// A shockwave triggered on a hit.
    Shockwave,
}