// VECTORIO render shaders.
//
// Three stages:
//   1. Line expansion — instanced quads expanded from world-space segments in the
//      vertex shader, antialiased falloff in the fragment shader, additive blend.
//   2. Bloom chain — bright-pass threshold, downsample + separable gaussian blur.
//   3. Composite — scene + bloom levels, tonemap, sRGB encode.

struct LineUniforms {
    view_proj: mat4x4<f32>,
    resolution: vec2<f32>,
};

@group(0) @binding(0) var<uniform> line_u: LineUniforms;

// Per-instance segment data. One instance per line segment.
struct Segment {
    p0: vec3<f32>,
    p1: vec3<f32>,
    color: vec4<f32>,
    width_px: f32,
};

@group(0) @binding(1) var<storage> segments: array<Segment>;

// Per-vertex corner of the unit quad: (-1,-1), (1,-1), (1,1), (-1,1).
// `side` is -1 or +1 — the fragment shader uses it for centreline distance.
struct VertexOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) side: f32,
    @location(1) color: vec4<f32>,
};

@vertex
fn vs_line(@builtin(vertex_index) vi: u32,
           @builtin(instance_index) ii: u32) -> VertexOut {
    let seg = segments[ii];

    // Expand the unit quad corner into a screen-space offset perpendicular to the
    // segment direction. Corners: 0=(-1,-1) 1=(1,-1) 2=(1,1) 3=(-1,1).
    var corner = vec2<f32>(-1.0, -1.0);
    if vi == 1u { corner = vec2<f32>(1.0, -1.0); }
    else if vi == 2u { corner = vec2<f32>(1.0, 1.0); }
    else if vi == 3u { corner = vec2<f32>(-1.0, 1.0); }

    // Project both endpoints to clip space.
    let c0 = line_u.view_proj * vec4<f32>(seg.p0, 1.0);
    let c1 = line_u.view_proj * vec4<f32>(seg.p1, 1.0);

    // Guard against degenerate (zero-length or behind-camera) segments: collapse
    // the quad to a point rather than producing NaN perpendiculars.
    if c0.w <= 0.0 || c1.w <= 0.0 {
        var out: VertexOut;
        out.pos = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        out.side = corner.x;
        out.color = vec4<f32>(0.0);
        return out;
    }

    // Screen-space positions (pixels).
    let s0 = (c0.xy / c0.w) * 0.5 + 0.5;
    let s1 = (c1.xy / c1.w) * 0.5 + 0.5;
    let px0 = vec2<f32>(s0.x, s0.y) * line_u.resolution;
    let px1 = vec2<f32>(s1.x, s1.y) * line_u.resolution;

    // Direction along the segment in pixels, and its perpendicular.
    let dir = px1 - px0;
    let len = length(dir);
    var perp = vec2<f32>(-dir.y, dir.x);
    if len > 0.0001 {
        perp = perp / len;
    } else {
        perp = vec2<f32>(1.0, 0.0);
    }

    // Half-width in pixels: the stroke width plus a glow margin so the additive
    // falloff has room to bleed into neighbouring pixels for the bloom pass.
    let half_w = seg.width_px * 0.5 + 2.0;

    // Interpolate along the segment by corner.y mapped to [0,1], then offset
    // perpendicular by corner.x. This gives the four quad corners correctly.
    let t = (corner.y + 1.0) * 0.5;
    let base = mix(px0, px1, t);
    let pixel_pos = base + perp * (corner.x * half_w);

    // Back to clip space.
    var out: VertexOut;
    out.pos = vec4<f32>(
        (pixel_pos.x / line_u.resolution.x) * 2.0 - 1.0,
        (pixel_pos.y / line_u.resolution.y) * 2.0 - 1.0,
        mix(c0.z, c1.z, t),
        1.0,
    );
    out.side = corner.x;
    out.color = seg.color;
    return out;
}

@fragment
fn fs_line(in: VertexOut) -> @location(0) vec4<f32> {
    // Distance from the centreline, 0 at centre, 1 at edge. Smoothstep gives a
    // soft antialiased falloff; the additive blend turns this into glow.
    let d = abs(in.side);
    let alpha = 1.0 - smoothstep(0.6, 1.0, d);
    // Premultiplied: colour scaled by alpha so additive blending accumulates correctly.
    return vec4<f32>(in.color.rgb * in.color.a * alpha, in.color.a * alpha);
}

// ---------------------------------------------------------------------------
// Bloom chain: fullscreen triangle passes.
// ---------------------------------------------------------------------------

struct FullscreenVSOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vi: u32) -> FullscreenVSOut {
    // Oversized triangle covering the viewport; no vertex buffer needed.
    var p = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var out: FullscreenVSOut;
    out.pos = vec4<f32>(p[vi], 0.0, 1.0);
    out.uv = (p[vi] + 1.0) * 0.5;
    return out;
}

@group(1) @binding(0) var scene_tex: texture_2d<f32>;
@group(1) @binding(1) var scene_samp: sampler;

struct BrightPassParams {
    threshold: f32,
    knee: f32,
};
@group(1) @binding(2) var<uniform> bright: BrightPassParams;

@fragment
fn fs_bright_pass(in: FullscreenVSOut) -> @location(0) vec4<f32> {
    let c = textureSample(scene_tex, scene_samp, in.uv).rgb;
    let lum = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    // Soft knee: below threshold-knee/2 output 0, above threshold+knee/2 output full.
    let soft = lum - bright.threshold + bright.knee;
    let contribution = clamp(soft / (2.0 * bright.knee + 0.0001), 0.0, 1.0);
    let weight = max(contribution * contribution * bright.threshold / (lum + 0.0001), 0.0);
    return vec4<f32>(c * weight, 1.0);
}

struct BlurParams {
    direction: vec2<f32>, // texel-sized step along the blur axis
};
@group(1) @binding(3) var<uniform> blur_u: BlurParams;

@fragment
fn fs_blur(in: FullscreenVSOut) -> @location(0) vec4<f32> {
    // 9-tap gaussian, weights sum to 1.
    let w = array<f32, 5>(0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);
    var result = textureSample(scene_tex, scene_samp, in.uv).rgb * w[0];
    for (var i = 1; i < 5; i++) {
        let off = blur_u.direction * f32(i);
        result += textureSample(scene_tex, scene_samp, in.uv + off).rgb * w[i];
        result += textureSample(scene_tex, scene_samp, in.uv - off).rgb * w[i];
    }
    return vec4<f32>(result, 1.0);
}

struct CompositeParams {
    bloom_weight: f32,
    exposure: f32,
};
@group(1) @binding(4) var<uniform> composite_u: CompositeParams;
@group(1) @binding(5) var bloom_tex: texture_2d<f32>;

@fragment
fn fs_composite(in: FullscreenVSOut) -> @location(0) vec4<f32> {
    let scene = textureSample(scene_tex, scene_samp, in.uv).rgb;
    let bloom = textureSample(bloom_tex, scene_samp, in.uv).rgb;
    var color = scene + bloom * composite_u.bloom_weight;

    // Exposure + Reinhard tonemap: keeps HDR neon colours from clipping to white.
    color *= composite_u.exposure;
    color = color / (1.0 + color);

    // sRGB encode for the swapchain.
    color = pow(color, vec3<f32>(1.0 / 2.2));
    return vec4<f32>(color, 1.0);
}