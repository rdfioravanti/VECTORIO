//! Minimal 4x4 matrix math for the 3D camera.
//!
//! Column-major, matching wgpu's uniform layout (`mat4x4<f32>` is a column-major
//! array of four `vec4`s). Hand-rolled rather than pulling in a math crate: the
//! render path needs exactly perspective + look-at + multiply, and keeping it here
//! means the camera stays unit-testable without a GPU.

/// A 4x4 matrix stored column-major: `m[col * 4 + row]`.
pub type Mat4 = [f32; 16];

pub const IDENTITY: Mat4 = [
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
];

/// Right-handed perspective projection, mapping `z` in `[-near, -far]` (view space)
/// to clip `[-w, w]`. `fov_y_radians` is the full vertical field of view.
pub fn perspective(fov_y_radians: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
    let f = 1.0 / (fov_y_radians * 0.5).tan();
    let mut m = [0.0; 16];
    m[0] = f / aspect.max(1e-6);
    m[5] = f;
    m[10] = (near + far) / (near - far);
    m[11] = -1.0;
    // Standard right-handed projection: z' = 2*far*near/(near-far) * w, so a point
    // at view z=-near lands exactly on the near clip plane (z == -w).
    m[14] = (2.0 * far * near) / (near - far);
    m
}

/// Right-handed look-at view matrix. `eye` looks toward `target`; `up` is the
/// world up hint (must not be parallel to the view direction).
pub fn look_at(eye: [f32; 3], target: [f32; 3], up: [f32; 3]) -> Mat4 {
    let forward = normalize(sub(target, eye));
    // Right = forward x up (right-handed: camera looks down -z in view space).
    let right = normalize(cross(forward, up));
    let true_up = cross(right, forward);

    [
        right[0], true_up[0], -forward[0], 0.0,
        right[1], true_up[1], -forward[1], 0.0,
        right[2], true_up[2], -forward[2], 0.0,
        -dot(right, eye), -dot(true_up, eye), dot(forward, eye), 1.0,
    ]
}

/// Multiply two column-major matrices: `a * b` (apply b first, then a).
pub fn mul(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut out = [0.0; 16];
    for col in 0..4 {
        for row in 0..4 {
            let mut sum = 0.0;
            for k in 0..4 {
                sum += a[k * 4 + row] * b[col * 4 + k];
            }
            out[col * 4 + row] = sum;
        }
    }
    out
}

/// Transform a point (w=1) by a matrix, returning clip-space `[x, y, z, w]`.
pub fn transform_point(m: &Mat4, p: [f32; 3]) -> [f32; 4] {
    let x = m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12];
    let y = m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13];
    let z = m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14];
    let w = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15];
    [x, y, z, w]
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn normalize(v: [f32; 3]) -> [f32; 3] {
    let len = dot(v, v).sqrt();
    if len < 1e-8 {
        [0.0, 0.0, 0.0]
    } else {
        [v[0] / len, v[1] / len, v[2] / len]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_leaves_points_unchanged() {
        let p = transform_point(&IDENTITY, [1.0, 2.0, 3.0]);
        assert_eq!(p, [1.0, 2.0, 3.0, 1.0]);
    }

    #[test]
    fn perspective_maps_center_to_center() {
        let m = perspective(1.0, 1.0, 1.0, 100.0);
        // A point straight ahead on the view axis (-z) must project to screen center.
        let p = transform_point(&m, [0.0, 0.0, -10.0]);
        assert!(p[3] > 0.0, "w must be positive in front of camera");
        assert!(p[0].abs() < 1e-5 && p[1].abs() < 1e-5, "center point was off-axis: {p:?}");
    }

    #[test]
    fn perspective_near_point_is_at_clip_edge() {
        let m = perspective(1.0, 1.0, 1.0, 100.0);
        // At z = -near, clip z should equal -w (the near plane boundary).
        let p = transform_point(&m, [0.0, 0.0, -1.0]);
        assert!((p[2] + p[3]).abs() < 1e-4, "near plane not at clip edge: {p:?}");
    }

    #[test]
    fn look_at_puts_target_on_negative_view_z_axis() {
        // A right-handed look-at maps the target to (0, 0, -distance) in view space:
        // the camera looks down -z, so the target sits at negative z.
        let m = look_at([0.0, 0.0, 5.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        let p = transform_point(&m, [0.0, 0.0, 0.0]);
        assert!(p[0].abs() < 1e-5 && p[1].abs() < 1e-5, "target not on view axis: {p:?}");
        assert!((p[2] + 5.0).abs() < 1e-4, "target should be 5 units in front: {p:?}");
    }

    #[test]
    fn mul_applies_right_then_left() {
        // Translate then scale: scaling a translated point scales the translation too.
        let t: Mat4 = [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            2.0, 3.0, 4.0, 1.0,
        ];
        let s: Mat4 = [
            2.0, 0.0, 0.0, 0.0,
            0.0, 2.0, 0.0, 0.0,
            0.0, 0.0, 2.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ];
        let m = mul(&s, &t);
        let p = transform_point(&m, [0.0, 0.0, 0.0]);
        assert_eq!(p, [4.0, 6.0, 8.0, 1.0], "scale must apply after translate");
    }

    #[test]
    fn view_matrix_is_orthonormal_rotation_plus_translation() {
        let m = look_at([3.0, 4.0, 5.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        // The three basis columns must be unit length and mutually orthogonal.
        let c0 = [m[0], m[1], m[2]];
        let c1 = [m[4], m[5], m[6]];
        let c2 = [m[8], m[9], m[10]];
        for c in [c0, c1, c2] {
            let len = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
            assert!((len - 1.0).abs() < 1e-5, "basis vector not unit: {len}");
        }
        assert!(dot(c0, c1).abs() < 1e-5 && dot(c0, c2).abs() < 1e-5 && dot(c1, c2).abs() < 1e-5);
    }
}