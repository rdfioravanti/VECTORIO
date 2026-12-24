//! `vectorio-render` — vector line rasterisation and glow.
//!
//! Stub for the vertical slice. The intended shape is a draw-list interface:
//! callers submit coloured line segments and the backend rasterises them. Keeping
//! the boundary at "submit lines" rather than exposing a pixel buffer means the
//! CPU (softbuffer) backend can be swapped for wgpu later without touching the
//! simulation or game code.

// The core dependency lands with increment 2, when the renderer starts reading
// `Polar` positions off the simulation state.
use vectorio_core as _;

/// A single line segment in world space, with a colour and stroke width.
#[derive(Debug, Clone, Copy)]
pub struct LineSeg {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
    pub color: [f32; 3],
    pub width: f32,
}

/// Backend-agnostic drawing target. Implemented by the software rasteriser now,
/// and by a GPU backend later if profiling calls for it.
pub trait Renderer {
    /// Queue a line segment for the current frame.
    fn submit_line(&mut self, seg: LineSeg);

    /// Present everything submitted since the last call.
    fn present(&mut self);
}