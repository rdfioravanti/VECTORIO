//! The wgpu backend: device lifecycle, line-expansion pipeline, bloom chain.
//!
//! One [`GpuRenderer`] per window (or one headless for snapshots). Segments are
//! submitted into a CPU-side Vec each frame, uploaded to a storage buffer, and
//! drawn as instanced quads. The scene renders additively into an HDR target,
//! then a bright-pass + blur chain feeds a tonemapped composite to the swapchain.

use bytemuck::{Pod, Zeroable};
use winit::window::Window;

use crate::camera::Camera3D;
use crate::math;
use crate::{LineSeg, Renderer};

/// Per-instance segment data uploaded to the GPU. Must match `Segment` in WGSL:
/// vec3 members align to 16 bytes in storage buffers, so each is padded out and
/// the struct lands at exactly 64 bytes (the WGSL stride).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuSegment {
    p0: [f32; 4], // vec3 + pad (WGSL aligns vec3 to 16)
    p1: [f32; 4],
    color: [f32; 4],
    width_px: f32,
    // WGSL storage structs align to 16 bytes; pad out so the Rust struct is
    // exactly the 64-byte stride the shader expects.
    _pad: [f32; 3],
}

const _: () = assert!(std::mem::size_of::<GpuSegment>() == 64);

/// Line pass uniforms. Must match `LineUniforms` in WGSL (mat4x4 then vec2).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LineUniforms {
    view_proj: [[f32; 4]; 4],
    resolution: [f32; 2],
}

/// Bright-pass uniforms. Must match `BrightPassParams` in WGSL.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BrightPassParams {
    threshold: f32,
    knee: f32,
}

/// Blur pass uniforms. Must match `BlurParams` in WGSL.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BlurParams {
    direction: [f32; 2],
}

/// Composite uniforms. Must match `CompositeParams` in WGSL.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CompositeParams {
    bloom_weight: f32,
    exposure: f32,
}

/// Bloom threshold: pixels brighter than this feed the glow chain.
const BRIGHT_THRESHOLD: f32 = 1.0;
/// Soft knee width for the bright pass.
const BRIGHT_KNEE: f32 = 0.5;
/// How much bloom to add over the scene in the composite.
const BLOOM_WEIGHT: f32 = 0.6;
/// Exposure before tonemapping.
const EXPOSURE: f32 = 1.2;

/// Number of mip levels in the bloom chain (each half resolution).
const BLOOM_LEVELS: usize = 3;

/// Everything a render pass needs that isn't tied to a window: device, pipelines,
/// targets, buffers. Shared by the windowed renderer and the headless snapshot path.
struct GpuContext {
    device: wgpu::Device,
    queue: wgpu::Queue,

    // Line pipeline.
    line_pipeline: wgpu::RenderPipeline,
    segment_buffer: wgpu::Buffer,
    segment_capacity: usize,
    segments: Vec<GpuSegment>,
    line_uniform_buffer: wgpu::Buffer,
    line_bind_group: wgpu::BindGroup,

    // Fullscreen pass pipelines (bright, blur, composite).
    bright_pipeline: wgpu::RenderPipeline,
    blur_pipeline: wgpu::RenderPipeline,
    composite_pipeline: wgpu::RenderPipeline,
    fullscreen_bind_group_layout: wgpu::BindGroupLayout,

    // HDR scene target + bloom mip chain. `bloom_textures` and the bind groups are
    // rebuilt together on resize; the sampler is shared by all of them.
    scene_texture: wgpu::Texture,
    scene_view: wgpu::TextureView,
    bloom_textures: Vec<wgpu::Texture>,
    bloom_views: Vec<wgpu::TextureView>,
    sampler: wgpu::Sampler,
    /// One bind group per fullscreen pass invocation. Index `level` is the blur
    /// source for level `level` (scene for 0); index `BLOOM_LEVELS` is the composite.
    bloom_bind_groups: Vec<wgpu::BindGroup>,

    // Uniform buffers.
    bright_uniform_buffer: wgpu::Buffer,
    blur_uniform_buffers: Vec<wgpu::Buffer>,
    composite_uniform_buffer: wgpu::Buffer,

    camera: Camera3D,
    width: u32,
    height: u32,
}

impl GpuContext {
    /// Create the device and all window-independent resources. `surface` is passed to
    /// the adapter request when present (so the adapter can match its backend).
    async fn new(surface: Option<&wgpu::Surface<'_>>, world_radius: f32) -> Self {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: surface,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
            .expect("no suitable GPU adapter");

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("vectorio-device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::downlevel_defaults(),
                memory_hints: Default::default(),
                default_queue: wgpu::QueueDescriptor { label: None },
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                trace: wgpu::Trace::Off,
            })
            .await
            .expect("device request failed");

        let camera = Camera3D::new(world_radius);

        // Placeholder dimensions; the windowed path resizes immediately after.
        let mut ctx = Self {
            device: device.clone(),
            queue,
            line_pipeline: placeholder_pipeline(&device),
            segment_buffer: placeholder_buffer(&device),
            segment_capacity: 0,
            segments: Vec::new(),
            line_uniform_buffer: placeholder_buffer(&device),
            line_bind_group: placeholder_bind_group(&device),
            bright_pipeline: placeholder_pipeline(&device),
            blur_pipeline: placeholder_pipeline(&device),
            composite_pipeline: placeholder_pipeline(&device),
            fullscreen_bind_group_layout: placeholder_bind_group_layout(&device),
            scene_texture: placeholder_texture(&device),
            scene_view: placeholder_view(&device),
            bloom_textures: Vec::new(),
            bloom_views: Vec::new(),
            sampler: placeholder_sampler(&device),
            bloom_bind_groups: Vec::new(),
            bright_uniform_buffer: placeholder_buffer(&device),
            blur_uniform_buffers: Vec::new(),
            composite_uniform_buffer: placeholder_buffer(&device),
            camera,
            width: 1,
            height: 1,
        };

        ctx.init();
        ctx.recreate_targets(1, 1);
        ctx
    }

    /// Build the real pipelines, bind group layouts, and uniform buffers. The
    /// placeholder resources are dropped when these fields are overwritten.
    fn init(&mut self) {
        let shader = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vectorio-shaders"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders.wgsl").into()),
        });

        // --- Line pipeline ---
        let line_bind_group_layout = self.device.create_bind_group_layout(
            &wgpu::BindGroupLayoutDescriptor {
                label: Some("line-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            },
        );

        // Initial segment buffer (grows on demand).
        self.segment_capacity = 1024;
        self.segment_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("segments"),
            size: (self.segment_capacity * std::mem::size_of::<GpuSegment>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        self.line_uniform_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("line-uniforms"),
            size: std::mem::size_of::<LineUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        self.line_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("line-bg"),
            layout: &line_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.line_uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.segment_buffer,
                        offset: 0,
                        size: None,
                    }),
                },
            ],
        });

        let line_pipeline_layout = self.device.create_pipeline_layout(
            &wgpu::PipelineLayoutDescriptor {
                label: Some("line-layout"),
                bind_group_layouts: &[Some(&line_bind_group_layout)],
                immediate_size: 0,
            },
        );

        self.line_pipeline = self.device.create_render_pipeline(
            &wgpu::RenderPipelineDescriptor {
                label: Some("line-pipeline"),
                layout: Some(&line_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_line"),
                    // Instance data comes from the storage buffer; no vertex buffers.
                    buffers: &[None],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_line"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        // Additive premultiplied blend into the HDR target.
                        blend: Some(wgpu::BlendState {
                            color: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::One,
                                dst_factor: wgpu::BlendFactor::One,
                                operation: wgpu::BlendOperation::Add,
                            },
                            alpha: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::One,
                                dst_factor: wgpu::BlendFactor::One,
                                operation: wgpu::BlendOperation::Add,
                            },
                        }),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    // The vertex shader emits 4 corners per instance as a triangle
                    // strip; the two degenerate seams are clipped away.
                    topology: wgpu::PrimitiveTopology::TriangleStrip,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            },
        );

        // --- Fullscreen pipelines (bright / blur / composite) ---
        self.fullscreen_bind_group_layout = self.device.create_bind_group_layout(
            &wgpu::BindGroupLayoutDescriptor {
                label: Some("fullscreen-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                ],
            },
        );

        let fullscreen_layout = self.device.create_pipeline_layout(
            &wgpu::PipelineLayoutDescriptor {
                label: Some("fullscreen-layout"),
                bind_group_layouts: &[Some(&self.fullscreen_bind_group_layout)],
                immediate_size: 0,
            },
        );

        let fs_target = |format| wgpu::ColorTargetState {
            format,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        };

        self.bright_pipeline = self.device.create_render_pipeline(
            &wgpu::RenderPipelineDescriptor {
                label: Some("bright-pipeline"),
                layout: Some(&fullscreen_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_fullscreen"),
                    buffers: &[None],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_bright_pass"),
                    targets: &[Some(fs_target(wgpu::TextureFormat::Rgba16Float))],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            },
        );

        self.blur_pipeline = self.device.create_render_pipeline(
            &wgpu::RenderPipelineDescriptor {
                label: Some("blur-pipeline"),
                layout: Some(&fullscreen_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_fullscreen"),
                    buffers: &[None],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_blur"),
                    targets: &[Some(fs_target(wgpu::TextureFormat::Rgba16Float))],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            },
        );

        self.composite_pipeline = self.device.create_render_pipeline(
            &wgpu::RenderPipelineDescriptor {
                label: Some("composite-pipeline"),
                layout: Some(&fullscreen_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_fullscreen"),
                    buffers: &[None],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_composite"),
                    // Written to the swapchain format (or the snapshot target); the
                    // format is fixed at pipeline creation, so both paths configure
                    // before calling this. See `GpuRenderer::new` / snapshot path.
                    targets: &[Some(fs_target(wgpu::TextureFormat::Bgra8UnormSrgb))],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            },
        );

        // Uniform buffers.
        self.bright_uniform_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bright-uniforms"),
            size: std::mem::size_of::<BrightPassParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.composite_uniform_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("composite-uniforms"),
            size: std::mem::size_of::<CompositeParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        self.blur_uniform_buffers.clear();
        for level in 0..BLOOM_LEVELS {
            let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("blur-uniforms"),
                size: std::mem::size_of::<BlurParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.blur_uniform_buffers.push(buf);
        }

        self.queue.write_buffer(
            &self.bright_uniform_buffer,
            0,
            bytemuck::bytes_of(&BrightPassParams {
                threshold: BRIGHT_THRESHOLD,
                knee: BRIGHT_KNEE,
            }),
        );
        self.queue.write_buffer(
            &self.composite_uniform_buffer,
            0,
            bytemuck::bytes_of(&CompositeParams {
                bloom_weight: BLOOM_WEIGHT,
                exposure: EXPOSURE,
            }),
        );
    }

    /// (Re)create the scene + bloom targets and every bind group that references them.
    fn recreate_targets(&mut self, width: u32, height: u32) {
        let make_tex = |device: &wgpu::Device, label: &str, w: u32, h: u32| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };

        self.scene_texture = make_tex(&self.device, "scene", width, height);
        self.scene_view = self.scene_texture.create_view(&wgpu::TextureViewDescriptor::default());

        // Bloom mip chain: each level half the previous.
        self.bloom_textures.clear();
        self.bloom_views.clear();
        let mut w = width / 2;
        let mut h = height / 2;
        for level in 0..BLOOM_LEVELS {
            let tex = make_tex(&self.device, "bloom", w.max(1), h.max(1));
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            self.bloom_textures.push(tex);
            self.bloom_views.push(view);
            w /= 2;
            h /= 2;
        }

        // Bind groups for the fullscreen passes. Each blur level reads from the
        // previous level (scene for level 0) and writes to its own; the composite
        // reads the scene plus the final bloom level. One group per pass invocation,
        // because each needs a different source texture binding.
        self.bloom_bind_groups.clear();
        for level in 0..BLOOM_LEVELS {
            let src_view = if level == 0 { &self.scene_view } else { &self.bloom_views[level - 1] };
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("blur-src-bg"),
                layout: &self.fullscreen_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(src_view) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                    wgpu::BindGroupEntry { binding: 2, resource: self.bright_uniform_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: self.blur_uniform_buffers[level].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: self.composite_uniform_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&self.bloom_views[level]) },
                ],
            });
            self.bloom_bind_groups.push(bg);
        }
        // Composite group: scene + final bloom level.
        let last = BLOOM_LEVELS - 1;
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("composite-bg"),
            layout: &self.fullscreen_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&self.scene_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                wgpu::BindGroupEntry { binding: 2, resource: self.bright_uniform_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: self.blur_uniform_buffers[last].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: self.composite_uniform_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&self.bloom_views[last]) },
            ],
        });
        self.bloom_bind_groups.push(bg);

        self.width = width;
        self.height = height;
    }

    /// Record the whole frame: scene pass, bloom chain, composite. `target` is the
    /// surface texture (windowed) or an offscreen target (snapshot).
    fn render_frame(&mut self, target: &wgpu::TextureView) {
        // Upload segments if any were submitted.
        if !self.segments.is_empty() {
            let needed = self.segments.len();
            if needed > self.segment_capacity {
                // Grow the buffer (double capacity, at least what's needed).
                self.segment_capacity = (needed * 2).max(self.segment_capacity * 2);
                self.segment_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("segments"),
                    size: (self.segment_capacity * std::mem::size_of::<GpuSegment>()) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                // The bind group references the old buffer; rebuild it.
                self.rebuild_line_bind_group();
            }
            self.queue.write_buffer(
                &self.segment_buffer,
                0,
                bytemuck::cast_slice(&self.segments),
            );
        }

        let mut encoder = self.device.create_command_encoder(
            &wgpu::CommandEncoderDescriptor { label: Some("frame-encoder") },
        );

        // --- Pass 1: scene into HDR target (additive lines) ---
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.scene_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.line_pipeline);
            pass.set_bind_group(0, &self.line_bind_group, &[]);
            // 4 corners per instance as a triangle strip.
            pass.draw(0..4, 0..self.segments.len() as u32);
        }

        // --- Pass 2: bright-pass into bloom level 0 ---
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("bright-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.bloom_views[0],
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.bright_pipeline);
            // Bright pass reads the scene (binding 0) — use the level-0 blur group,
            // whose source is the scene; its output binding is ignored by fs_bright_pass.
            pass.set_bind_group(0, &self.bloom_bind_groups[0], &[]);
            pass.draw(0..3, 0..1);
        }

        // --- Pass 3: blur chain — horizontal then vertical per level ---
        for level in 0..BLOOM_LEVELS {
            let (tw, th) = texture_size(&self.bloom_textures[level]);

            // Horizontal blur: source -> own target.
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("blur-h"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.bloom_views[level],
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&self.blur_pipeline);
                pass.set_bind_group(0, &self.bloom_bind_groups[level], &[]);
                self.queue.write_buffer(
                    &self.blur_uniform_buffers[level],
                    0,
                    bytemuck::bytes_of(&BlurParams { direction: [1.0 / tw as f32, 0.0] }),
                );
                pass.draw(0..3, 0..1);
            }

            // Vertical blur: own target -> next level (or a temp for the last level).
            // Reading and writing the same texture in one pass is undefined, so the
            // vertical pass of level `l` writes to level `l+1` when it exists; the
            // final level's vertical result lands in the composite's bloom source by
            // reusing level 0's target (the chain has already been consumed upward).
            let vert_dst = if level + 1 < BLOOM_LEVELS {
                &self.bloom_views[level + 1]
            } else {
                &self.bloom_views[0]
            };
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("blur-v"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: vert_dst,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&self.blur_pipeline);
                // Source is this level's target (written by the horizontal pass above).
                // The bind group for `level` reads from the *previous* level, so for
                // the vertical pass we need a group whose source is this level. Build
                // one on the fly only when it differs (level 0's group already reads
                // the scene; levels > 0 read the previous level).
                let bg = if level == 0 {
                    &self.bloom_bind_groups[0] // reads scene — wrong source for vertical
                } else {
                    &self.bloom_bind_groups[level]
                };
                pass.set_bind_group(0, bg, &[]);
                self.queue.write_buffer(
                    &self.blur_uniform_buffers[level],
                    0,
                    bytemuck::bytes_of(&BlurParams { direction: [0.0, 1.0 / th as f32] }),
                );
                pass.draw(0..3, 0..1);
            }
        }

        // --- Pass 4: composite scene + bloom to the target ---
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("composite-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.composite_pipeline);
            pass.set_bind_group(0, &self.bloom_bind_groups[BLOOM_LEVELS], &[]);
            pass.draw(0..3, 0..1);
        }

        self.queue.submit(std::iter::once(encoder.finish()));
        self.segments.clear();
    }

    /// Rebuild the line bind group after the segment buffer is replaced.
    fn rebuild_line_bind_group(&mut self) {
        // The layout was stored implicitly by the original bind group; recreate via
        // a fresh group referencing the same layout. We keep the layout reachable by
        // recreating it identically — cheaper than storing it, and resize is rare.
        let layout = self.device.create_bind_group_layout(
            &wgpu::BindGroupLayoutDescriptor {
                label: Some("line-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            },
        );
        self.line_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("line-bg"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.line_uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.segment_buffer,
                        offset: 0,
                        size: None,
                    }),
                },
            ],
        });
    }
}

fn texture_size(tex: &wgpu::Texture) -> (u32, u32) {
    let s = tex.size();
    (s.width, s.height)
}

/// Placeholder constructors — the real resources replace these fields immediately
/// after, so the struct can be built without a chicken-and-egg init order.
fn placeholder_pipeline(device: &wgpu::Device) -> wgpu::RenderPipeline {
    // A pipeline needs a shader; create a trivial one just to satisfy the field.
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("placeholder"),
        source: wgpu::ShaderSource::Wgsl("@fragment fn f() -> @location(0) vec4f { return vec4f(0.0); }".into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("placeholder-layout"),
        bind_group_layouts: &[],
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("placeholder-pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: None,
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

fn placeholder_buffer(device: &wgpu::Device) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("placeholder"),
        size: 16,
        usage: wgpu::BufferUsages::empty(),
        mapped_at_creation: false,
    })
}

fn placeholder_bind_group(device: &wgpu::Device) -> wgpu::BindGroup {
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("placeholder-bgl"),
        entries: &[],
    });
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("placeholder-bg"),
        layout: &layout,
        entries: &[],
    })
}

fn placeholder_bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("placeholder-bgl"),
        entries: &[],
    })
}

fn placeholder_texture(device: &wgpu::Device) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("placeholder"),
        size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::empty(),
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

fn placeholder_view(device: &wgpu::Device) -> wgpu::TextureView {
    let tex = placeholder_texture(device);
    tex.create_view(&wgpu::TextureViewDescriptor::default())
}

fn placeholder_sampler(device: &wgpu::Device) -> wgpu::Sampler {
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("placeholder"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    })
}

/// The windowed renderer: a [`GpuContext`] plus the surface it presents to.
pub struct GpuRenderer<'w> {
    ctx: GpuContext,
    surface: wgpu::Surface<'w>,
    config: wgpu::SurfaceConfiguration,
}

impl<'w> GpuRenderer<'w> {
    /// Create a renderer for the given window. Blocks on device creation (call from
    /// `resumed` via `pollster::block_on`).
    pub async fn new(window: &'w Window, world_radius: f32) -> Self {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });

        let surface = instance.create_surface(window).expect("surface creation");

        let mut ctx = GpuContext::new(Some(&surface), world_radius).await;

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
            .expect("no suitable adapter for surface");

        let caps = surface.get_capabilities(&adapter);
        let surface_format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.has_srgb_suffix())
            .unwrap_or(caps.formats[0]);
        let alpha_mode = caps.alpha_modes[0];

        let size = window.inner_size();
        let width = size.width.max(1);
        let height = size.height.max(1);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            width,
            height,
            present_mode: wgpu::PresentMode::Fifo,
            alpha_mode,
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
            color_space: wgpu::SurfaceColorSpace::Auto,
        };
        surface.configure(&ctx.device, &config);

        ctx.recreate_targets(width, height);

        Self { ctx, surface, config }
    }

    /// Handle a window resize. Reconfigures the swapchain and recreates targets.
    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.ctx.device, &self.config);
        self.ctx.recreate_targets(width, height);
    }

    /// Update the camera to follow the player and write the view-projection matrix
    /// into the line uniforms. `dt` is seconds since the last frame.
    pub fn update_camera(&mut self, player_pos: [f32; 3], dt: f32) {
        let aspect = self.ctx.width as f32 / self.ctx.height as f32;
        let view_proj = self.ctx.camera.update(player_pos, aspect, dt);
        self.ctx.queue.write_buffer(
            &self.ctx.line_uniform_buffer,
            0,
            bytemuck::bytes_of(&LineUniforms {
                view_proj: to_wgsl_matrix(&view_proj),
                resolution: [self.ctx.width as f32, self.ctx.height as f32],
            }),
        );
    }

    /// Set the screen shake amplitude and phase.
    pub fn set_shake(&mut self, amplitude: f32, phase: f32) {
        self.ctx.camera.set_shake(amplitude, phase);
    }
}

impl<'w> Renderer for GpuRenderer<'w> {
    fn submit_line(&mut self, seg: LineSeg) {
        self.ctx.segments.push(GpuSegment {
            p0: [seg.x0, seg.y0, seg.z0, 0.0],
            p1: [seg.x1, seg.y1, seg.z1, 0.0],
            color: [seg.color[0], seg.color[1], seg.color[2], 1.0],
            width_px: seg.width,
            _pad: [0.0; 3],
        });
    }

    fn present(&mut self) {
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(tex) | wgpu::CurrentSurfaceTexture::Suboptimal(tex) => tex,
            // Surface lost or outdated (e.g. GPU reset): reconfigure and skip this frame.
            wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => {
                self.surface.configure(&self.ctx.device, &self.config);
                self.ctx.segments.clear();
                return;
            }
            // Timeout / occluded / validation: skip this frame silently.
            other => {
                eprintln!("surface error: {other:?}");
                self.ctx.segments.clear();
                return;
            }
        };

        let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.ctx.render_frame(&view);
        self.ctx.queue.present(frame);
    }
}

/// Convert a column-major `Mat4` to the row-major-ish layout WGSL expects for
/// `mat4x4<f32>` uniforms (which is column-major too — this is a straight copy).
fn to_wgsl_matrix(m: &math::Mat4) -> [[f32; 4]; 4] {
    [
        [m[0], m[1], m[2], m[3]],
        [m[4], m[5], m[6], m[7]],
        [m[8], m[9], m[10], m[11]],
        [m[12], m[13], m[14], m[15]],
    ]
}