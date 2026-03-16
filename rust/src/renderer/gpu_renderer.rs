//! wgpu-based GPU renderer for sphere tracing.
//!
//! Uploads scene geometry as a flat GpuObject buffer and dispatches
//! the WGSL sphere tracing compute shader.

use std::sync::Arc;
use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use super::camera::GpuCameraUniform;

// ──────────────────────────────────────────────────────────────────────────────
//  GPU TYPES (must match WGSL struct layout)
// ──────────────────────────────────────────────────────────────────────────────

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuMaterial {
    pub color:       [f32; 3],
    pub alpha:       f32,
    pub metallic:    f32,
    pub roughness:   f32,
    pub ior:         f32,
    pub diffusivity: f32,
    pub emissivity:  f32,
    pub radiance:    [f32; 3],
    pub _pad:        f32,
}

impl From<crate::geometry::material::Material> for GpuMaterial {
    fn from(m: crate::geometry::material::Material) -> Self {
        Self {
            color: m.color,
            alpha: m.alpha,
            metallic: m.metallic,
            roughness: m.roughness,
            ior: m.ior,
            diffusivity: m.diffusivity,
            emissivity: m.emissivity,
            radiance: m.radiance,
            _pad: 0.0,
        }
    }
}

/// Object type IDs matching WGSL constants.
#[repr(u32)]
#[derive(Debug, Clone, Copy)]
pub enum GpuObjectType {
    Sphere    = 0,
    Box       = 1,
    Torus     = 2,
    Cylinder  = 3,
    Capsule   = 4,
    Plane     = 5,
    Gyroid    = 6,
    SchwarzP  = 7,
    SchwarzD  = 8,
    Lidinoid  = 9,
    Neovius   = 10,
}

/// CSG mode IDs matching WGSL constants.
#[repr(u32)]
#[derive(Debug, Clone, Copy)]
pub enum GpuCsgMode {
    None         = 0,
    Union        = 1,
    Subtraction  = 2,
    Intersection = 3,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuObject {
    pub type_id:     u32,
    pub csg_mode:    u32,
    pub csg_k:       f32,
    pub csg_partner: i32,
    pub center:      [f32; 3],
    pub _pad0:       f32,
    /// Quaternion [x, y, z, w]
    pub orientation: [f32; 4],
    /// Type-specific params
    pub params:      [f32; 4],
    pub material:    GpuMaterial,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuLight {
    pub position:  [f32; 3],
    pub kind:      u32,       // 0 = point, 1 = directional
    pub color:     [f32; 3],
    pub intensity: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuSceneUniforms {
    pub num_objects:  u32,
    pub num_lights:   u32,
    pub max_steps:    u32,
    pub hit_epsilon:  f32,
    pub over_relax:   f32,
    pub shadow_steps: u32,
    pub ambient:      [f32; 3],
    pub _pad:         f32,
}

// ──────────────────────────────────────────────────────────────────────────────
//  RENDERER
// ──────────────────────────────────────────────────────────────────────────────

pub struct GpuRenderer {
    device:           wgpu::Device,
    queue:            wgpu::Queue,
    surface:          wgpu::Surface<'static>,
    surface_config:   wgpu::SurfaceConfiguration,
    width:            u32,
    height:           u32,
    // Keep the Arc alive so surface doesn't dangle
    _window:          Arc<winit::window::Window>,

    // Compute pipeline
    compute_pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,

    // Output buffer (RGBA8 pixels)
    output_buffer:    wgpu::Buffer,
    // Staging buffer for CPU readback
    staging_buffer:   wgpu::Buffer,

    // Display pipeline (blit compute output to screen)
    blit_pipeline:    wgpu::RenderPipeline,
    blit_bind_group_layout: wgpu::BindGroupLayout,
    output_texture:   wgpu::Texture,
    output_texture_view: wgpu::TextureView,
    sampler:          wgpu::Sampler,
}

impl GpuRenderer {
    pub async fn new(
        window: Arc<winit::window::Window>,
        width: u32,
        height: u32,
    ) -> Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..Default::default()
        });

        let surface = instance.create_surface(Arc::clone(&window))?;

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await
            .ok_or_else(|| anyhow::anyhow!("No suitable GPU adapter found"))?;

        log::info!("Using adapter: {:?}", adapter.get_info());

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("FluidForm Device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::default(),
                    memory_hints: Default::default(),
                },
                None,
            )
            .await?;

        let surface_caps = surface.get_capabilities(&adapter);
        let surface_format = surface_caps
            .formats
            .iter()
            .find(|f| f.is_srgb())
            .copied()
            .unwrap_or(surface_caps.formats[0]);

        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            width,
            height,
            present_mode: wgpu::PresentMode::Fifo,
            alpha_mode: surface_caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &surface_config);

        // ── Compute shader ──────────────────────────────────────────────────
        let shader_src = include_str!("shaders/sphere_trace.wgsl");
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Sphere Trace Shader"),
            source: wgpu::ShaderSource::Wgsl(shader_src.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Compute BGL"),
            entries: &[
                // 0: camera uniform
                bgl_entry(0, wgpu::BufferBindingType::Uniform, false),
                // 1: scene uniform
                bgl_entry(1, wgpu::BufferBindingType::Uniform, false),
                // 2: objects storage
                bgl_entry(2, wgpu::BufferBindingType::Storage { read_only: true }, false),
                // 3: lights storage
                bgl_entry(3, wgpu::BufferBindingType::Storage { read_only: true }, false),
                // 4: output storage
                bgl_entry(4, wgpu::BufferBindingType::Storage { read_only: false }, false),
            ],
        });

        let compute_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Compute Layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Sphere Trace Pipeline"),
            layout: Some(&compute_layout),
            module: &shader,
            entry_point: "main",
            compilation_options: Default::default(),
            cache: None,
        });

        // ── Output buffer (pixel array) ─────────────────────────────────────
        let pixel_count = (width * height) as u64;
        let output_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Output Buffer"),
            size: pixel_count * 4, // 4 bytes per RGBA8 pixel
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let staging_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Staging Buffer"),
            size: pixel_count * 4,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        // ── Output texture for display ──────────────────────────────────────
        let output_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Output Texture"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let output_texture_view = output_texture.create_view(&Default::default());

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        // ── Blit pipeline (display compute result) ──────────────────────────
        let blit_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Blit Shader"),
            source: wgpu::ShaderSource::Wgsl(BLIT_SHADER.into()),
        });

        let blit_bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Blit BGL"),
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
            ],
        });

        let blit_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Blit Layout"),
            bind_group_layouts: &[&blit_bind_group_layout],
            push_constant_ranges: &[],
        });

        let blit_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Blit Pipeline"),
            layout: Some(&blit_layout),
            vertex: wgpu::VertexState {
                module: &blit_shader,
                entry_point: "vs_main",
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &blit_shader,
                entry_point: "fs_main",
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        Ok(Self {
            device,
            queue,
            surface,
            surface_config,
            width,
            height,
            _window: window,
            compute_pipeline,
            bind_group_layout,
            output_buffer,
            staging_buffer,
            blit_pipeline,
            blit_bind_group_layout,
            output_texture,
            output_texture_view,
            sampler,
        })
    }

    // ── Accessors for external renderers (egui-wgpu) ────────────────────────

    pub fn device(&self) -> &wgpu::Device { &self.device }
    pub fn queue(&self)  -> &wgpu::Queue  { &self.queue  }
    pub fn surface_format(&self) -> wgpu::TextureFormat { self.surface_config.format }

    // ────────────────────────────────────────────────────────────────────────

    /// Run the sphere-trace compute pass + blit to the swap-chain texture.
    ///
    /// Returns the `SurfaceTexture` **without calling `present()`** so the
    /// caller can render additional passes (e.g. egui) before presenting.
    pub fn render_frame(
        &self,
        camera_uniform: &GpuCameraUniform,
        scene_uniform: &GpuSceneUniforms,
        objects: &[GpuObject],
        lights: &[GpuLight],
    ) -> Result<wgpu::SurfaceTexture> {
        // Upload uniforms/buffers
        let camera_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Camera UB"),
            contents: bytemuck::bytes_of(camera_uniform),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let scene_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Scene UB"),
            contents: bytemuck::bytes_of(scene_uniform),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        // Ensure non-empty buffers (wgpu requires size > 0)
        let obj_data: Vec<GpuObject> = if objects.is_empty() {
            vec![GpuObject::zeroed()]
        } else {
            objects.to_vec()
        };
        let light_data: Vec<GpuLight> = if lights.is_empty() {
            vec![GpuLight::zeroed()]
        } else {
            lights.to_vec()
        };

        let objects_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Objects SB"),
            contents: bytemuck::cast_slice(&obj_data),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let lights_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Lights SB"),
            contents: bytemuck::cast_slice(&light_data),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        // Build bind group
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Compute BG"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: camera_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: scene_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: objects_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: lights_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: self.output_buffer.as_entire_binding() },
            ],
        });

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Frame Encoder"),
        });

        // ── Dispatch compute ────────────────────────────────────────────────
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Sphere Trace Pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.compute_pipeline);
            cpass.set_bind_group(0, &bind_group, &[]);
            // Workgroup size is 8x8
            let wg_x = (self.width + 7) / 8;
            let wg_y = (self.height + 7) / 8;
            cpass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        // ── Copy output buffer → texture ────────────────────────────────────
        encoder.copy_buffer_to_texture(
            wgpu::ImageCopyBuffer {
                buffer: &self.output_buffer,
                layout: wgpu::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(self.width * 4),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::ImageCopyTexture {
                texture: &self.output_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d { width: self.width, height: self.height, depth_or_array_layers: 1 },
        );

        // ── Blit texture → swapchain ────────────────────────────────────────
        let surface_texture = self.surface.get_current_texture()?;
        let view = surface_texture.texture.create_view(&Default::default());

        let blit_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Blit BG"),
            layout: &self.blit_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&self.output_texture_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });

        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Blit Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rpass.set_pipeline(&self.blit_pipeline);
            rpass.set_bind_group(0, &blit_bg, &[]);
            rpass.draw(0..3, 0..1); // Full-screen triangle
        }

        self.queue.submit(std::iter::once(encoder.finish()));

        Ok(surface_texture)
    }

    pub fn resize(&mut self, new_width: u32, new_height: u32) {
        if new_width == 0 || new_height == 0 {
            return;
        }
        self.width = new_width;
        self.height = new_height;
        self.surface_config.width = new_width;
        self.surface_config.height = new_height;
        self.surface.configure(&self.device, &self.surface_config);
    }

    pub fn width(&self) -> u32  { self.width }
    pub fn height(&self) -> u32 { self.height }
}

// ── Helper ────────────────────────────────────────────────────────────────────

fn bgl_entry(binding: u32, ty: wgpu::BufferBindingType, has_dynamic_offset: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset,
            min_binding_size: None,
        },
        count: None,
    }
}

// ─────────────────────────────────────────────────────────────────────────────
//  BLIT SHADER (full-screen triangle to display compute output texture)
// ─────────────────────────────────────────────────────────────────────────────

const BLIT_SHADER: &str = r#"
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
    // Full-screen triangle trick
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    var uv = array<vec2<f32>, 3>(
        vec2<f32>(0.0, 1.0),
        vec2<f32>(2.0, 1.0),
        vec2<f32>(0.0, -1.0),
    );
    var out: VsOut;
    out.pos = vec4<f32>(pos[vi], 0.0, 1.0);
    out.uv  = uv[vi];
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return textureSample(tex, smp, in.uv);
}
"#;
