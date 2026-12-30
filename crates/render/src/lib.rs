//! `vectorio-render` — GPU vector rendering with 3D perspective and HDR bloom.
//!
//! The public boundary is a draw list: callers submit coloured line segments in
//! *world* space (z=0 for the flat playfield), and the backend handles projection,
//! rasterisation, and bloom on the GPU via wgpu. Keeping it at "submit lines" means
//! the simulation never sees pixels.
//!
//! # Pipeline
//!
//! 1. Segments are expanded into screen-space quads by the vertex shader (real
//!    stroke width + antialiasing on all backends, unlike `LineList`).
//! 2. The scene renders additively into an HDR (`Rgba16Float`) target — colours
//!    above 1.0 survive to drive the bloom.
//! 3. Bright-pass → downsample → separable gaussian blur → composite with tonemap.

mod camera;
mod gpu;
mod math;

pub use camera::Camera3D;
pub use gpu::GpuRenderer;

/// A single line segment in world space, with a colour and stroke width.
#[derive(Debug, Clone, Copy)]
pub struct LineSeg {
    pub x0: f32,
    pub y0: f32,
    pub z0: f32,
    pub x1: f32,
    pub y1: f32,
    pub z1: f32,
    /// Linear RGB. Values above 1.0 are allowed and drive the bloom.
    pub color: [f32; 3],
    /// Stroke width in *screen* pixels.
    pub width: f32,
}

impl LineSeg {
    /// Create a segment in the z=0 plane (the flat playfield).
    pub fn new(
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        color: [f32; 3],
        width: f32,
    ) -> Self {
        Self { x0, y0, z0: 0.0, x1, y1, z1: 0.0, color, width }
    }

    /// Create a segment with explicit z coordinates (for 3D effects).
    pub fn new_3d(
        p0: [f32; 3],
        p1: [f32; 3],
        color: [f32; 3],
        width: f32,
    ) -> Self {
        Self {
            x0: p0[0], y0: p0[1], z0: p0[2],
            x1: p1[0], y1: p1[1], z1: p1[2],
            color,
            width,
        }
    }
}

/// Backend-agnostic drawing target.
pub trait Renderer {
    /// Queue a line segment for the current frame.
    fn submit_line(&mut self, seg: LineSeg);

    /// Queue a polyline (connected segments) with a shared colour and width.
    fn submit_polyline(&mut self, points: &[[f32; 3]], color: [f32; 3], width: f32) {
        for w in points.windows(2) {
            self.submit_line(LineSeg::new_3d(w[0], w[1], color, width));
        }
    }

    /// Present everything submitted since the last call.
    fn present(&mut self);
}