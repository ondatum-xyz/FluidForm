//! FluidForm — Rust port of the Python/Taichi implicit geometry engine.
//!
//! Entry point: parses CLI arguments and dispatches to render, export, or rocket.
//!
//! Architecture:
//!   - `geometry/`      → SDF primitives, TPMS lattices, CSG operations (CPU-side)
//!   - `acceleration/`  → BVH tree, spatial hash, fluid simulation
//!   - `renderer/`      → wgpu compute sphere tracer + orbit camera
//!   - `scene.rs`       → High-level scene builder / GPU upload adapter
//!   - `export/`        → Marching cubes, STL, mesh stats
//!   - `rocket/`        → Parametric rocket engine geometry (Phase 1)
//!   - `ui/`            → egui side panel (controls, slicing, export)

mod acceleration;
mod export;
mod fluid;
mod geometry;
mod renderer;
mod rocket;
mod scene;
mod ui;

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use glam::Vec3;
use winit::{
    application::ApplicationHandler,
    dpi::PhysicalSize,
    event::{ElementState, MouseButton, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    window::{Window, WindowId},
};

use renderer::{Camera, CameraInput, GpuRenderer};
use scene::{ObjectBuilder, Scene};
use geometry::material::Material;
use ui::UiState;

// ──────────────────────────────────────────────────────────────────────────────
//  CLI DEFINITION
// ──────────────────────────────────────────────────────────────────────────────

#[derive(Parser)]
#[command(name = "fluidform", version, about = "FluidForm implicit geometry engine")]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Export the example scene to STL via marching cubes
    Export {
        /// Output STL file path
        #[arg(short, long)]
        stl: String,
        /// Voxel resolution per axis (default 64)
        #[arg(short, long, default_value = "64")]
        resolution: usize,
    },
    /// Rocket engine design tools
    Rocket {
        #[command(subcommand)]
        action: RocketCommands,
    },
}

#[derive(Subcommand)]
enum RocketCommands {
    /// Build and validate a rocket engine from a JSON params file
    Design {
        /// Path to EngineParams JSON file
        #[arg(short, long)]
        params: String,
    },
}

// ──────────────────────────────────────────────────────────────────────────────
//  MAIN DISPATCH
// ──────────────────────────────────────────────────────────────────────────────

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let cli = Cli::parse();

    match cli.command {
        None => run_render_window(),
        Some(Commands::Export { stl, resolution }) => run_export_stl(&stl, resolution),
        Some(Commands::Rocket { action }) => match action {
            RocketCommands::Design { params } => rocket::run_design(&params),
        },
    }
}

// ──────────────────────────────────────────────────────────────────────────────
//  EXPORT SUBCOMMAND
// ──────────────────────────────────────────────────────────────────────────────

fn run_export_stl(output_path: &str, resolution: usize) -> Result<()> {
    use export::marching_cubes::{extract, McParams};
    use export::mesh_stats::compute_stats;
    use export::stl::write_stl_file;
    use geometry::csg::CsgNode;
    use geometry::primitives::{Box3, Sphere};
    use geometry::Sdf;

    log::info!("Exporting example scene to '{output_path}' at {resolution}³...");

    // Build a simple example geometry for export (sphere with gyroid infill)
    let sphere = Sphere::new(1.5);
    let box3 = Box3::new(Vec3::splat(3.0));
    let csg = CsgNode::union(sphere, box3, 0.0);

    let (bb_min, bb_max) = csg.aabb();
    let params = McParams::from_aabb(bb_min, bb_max, resolution, 0.1);

    log::info!("Sampling SDF grid ({resolution}³)...");
    let result = extract(|p| csg.sdf(p), &params);
    log::info!(
        "Extracted {} vertices, {} triangles",
        result.vertex_count(),
        result.triangle_count()
    );

    let stats = compute_stats(&result);
    log::info!(
        "Mesh: watertight={}, volume={:.4}, surface_area={:.4}, boundary_edges={}",
        stats.is_watertight,
        stats.volume,
        stats.surface_area,
        stats.boundary_edge_count,
    );

    write_stl_file(std::path::Path::new(output_path), &result)
        .with_context(|| format!("Failed to write STL to '{output_path}'"))?;

    log::info!("STL written to '{output_path}'");
    Ok(())
}

// ──────────────────────────────────────────────────────────────────────────────
//  INTERACTIVE RENDER WINDOW
// ──────────────────────────────────────────────────────────────────────────────

fn run_render_window() -> Result<()> {
    log::info!("FluidForm Rust renderer starting...");

    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Poll);

    let mut app = App::new();
    event_loop.run_app(&mut app)?;

    Ok(())
}

// ──────────────────────────────────────────────────────────────────────────────
//  APPLICATION STATE
// ──────────────────────────────────────────────────────────────────────────────

struct App {
    window:      Option<Arc<Window>>,
    gpu:         Option<GpuRenderer>,
    camera:      Camera,
    input:       CameraInput,
    scene:       Scene,
    last_cursor: Option<(f32, f32)>,

    // egui integration
    egui_ctx:      egui::Context,
    egui_winit:    Option<egui_winit::State>,
    egui_renderer: Option<egui_wgpu::Renderer>,
    ui_state:      UiState,

    // FPS tracking
    frame_times: VecDeque<Instant>,
}

impl App {
    fn new() -> Self {
        let scene = build_example_scene();
        Self {
            window:      None,
            gpu:         None,
            camera:      Camera::new(16.0 / 9.0),
            input:       CameraInput::default(),
            scene,
            last_cursor: None,

            egui_ctx:      egui::Context::default(),
            egui_winit:    None,
            egui_renderer: None,
            ui_state:      UiState::default(),

            frame_times: VecDeque::with_capacity(64),
        }
    }

    fn render(&mut self) {
        let Some(gpu) = self.gpu.as_ref() else { return };
        let Some(window) = self.window.as_ref() else { return };

        // ── Camera input ─────────────────────────────────────────────────────
        let sensitivity = 0.005_f32;
        if self.input.left_btn {
            let (dx, dy) = self.input.mouse_delta;
            self.camera.orbit(dx * sensitivity, -dy * sensitivity);
        }
        if self.input.right_btn {
            let (dx, dy) = self.input.mouse_delta;
            let pan_speed = self.camera.distance * 0.001;
            self.camera.pan(-dx * pan_speed, dy * pan_speed);
        }
        if self.input.scroll.abs() > 0.0 {
            self.camera.zoom(self.input.scroll);
        }
        self.input.mouse_delta = (0.0, 0.0);
        self.input.scroll = 0.0;

        // ── Apply UI settings to scene ───────────────────────────────────────
        self.scene.max_steps    = self.ui_state.max_steps;
        self.scene.over_relax   = self.ui_state.over_relax;
        self.scene.shadow_steps = self.ui_state.shadow_steps;

        // ── Compute + blit (no present yet) ──────────────────────────────────
        let cam_uniform = self.camera.to_gpu_uniform(gpu.width(), gpu.height());
        let (gpu_objects, gpu_lights, scene_uniform) = self.scene.to_gpu();

        let surface_texture = match gpu.render_frame(
            &cam_uniform,
            &scene_uniform,
            &gpu_objects,
            &gpu_lights,
        ) {
            Ok(st) => st,
            Err(e) => {
                log::error!("Render error: {e}");
                return;
            }
        };
        let surface_view = surface_texture.texture.create_view(&Default::default());

        // ── egui panel ───────────────────────────────────────────────────────
        let raw_input = match self.egui_winit.as_mut() {
            Some(ew) => ew.take_egui_input(window),
            None     => return,
        };

        // Clone context handle (Arc<_>) to avoid self-borrow conflict in closure
        let ctx = self.egui_ctx.clone();
        let full_output = ctx.run(raw_input, |ctx| {
            self.ui_state.panel(ctx);
        });

        if let Some(ew) = self.egui_winit.as_mut() {
            ew.handle_platform_output(window, full_output.platform_output);
        }

        // ── Render egui on top of the blit ───────────────────────────────────
        let Some(egui_renderer) = self.egui_renderer.as_mut() else { return };

        let paint_jobs = ctx.tessellate(full_output.shapes, full_output.pixels_per_point);
        let screen_desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [gpu.width(), gpu.height()],
            pixels_per_point: window.scale_factor() as f32,
        };

        for (id, delta) in &full_output.textures_delta.set {
            egui_renderer.update_texture(gpu.device(), gpu.queue(), *id, delta);
        }

        let mut encoder = gpu.device().create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("egui encoder"),
        });

        egui_renderer.update_buffers(
            gpu.device(),
            gpu.queue(),
            &mut encoder,
            &paint_jobs,
            &screen_desc,
        );

        {
            // egui-wgpu 0.29 requires a RenderPass<'static>; erase the borrow with
            // forget_lifetime() then drop the pass before encoder.finish().
            let mut rpass = encoder
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("egui render pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &surface_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load:  wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes:         None,
                    occlusion_query_set:      None,
                })
                .forget_lifetime();
            egui_renderer.render(&mut rpass, &paint_jobs, &screen_desc);
        }

        gpu.queue().submit([encoder.finish()]);

        for id in &full_output.textures_delta.free {
            egui_renderer.free_texture(id);
        }

        surface_texture.present();

        // ── FPS ──────────────────────────────────────────────────────────────
        let now = Instant::now();
        self.frame_times.push_back(now);
        if self.frame_times.len() > 60 {
            self.frame_times.pop_front();
        }
        if self.frame_times.len() >= 2 {
            let elapsed = self
                .frame_times
                .back()
                .unwrap()
                .duration_since(*self.frame_times.front().unwrap());
            self.ui_state.fps =
                (self.frame_times.len() - 1) as f32 / elapsed.as_secs_f32();
        }

        // ── Export (triggered by UI button) ──────────────────────────────────
        if self.ui_state.export_triggered {
            self.ui_state.export_triggered = false;
            let path = self.ui_state.export_path.clone();
            log::info!("Exporting scene to '{path}'...");
            if let Err(e) = run_export_stl(&path, 64) {
                log::error!("Export failed: {e}");
            } else {
                log::info!("Export complete: '{path}'");
            }
        }

        window.request_redraw();
    }
}

// ──────────────────────────────────────────────────────────────────────────────
//  winit ApplicationHandler
// ──────────────────────────────────────────────────────────────────────────────

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        let window = Arc::new(
            event_loop
                .create_window(
                    Window::default_attributes()
                        .with_title("FluidForm — Rust Renderer")
                        .with_inner_size(PhysicalSize::new(1280u32, 720u32)),
                )
                .expect("Failed to create window"),
        );

        let (w, h) = {
            let s = window.inner_size();
            (s.width, s.height)
        };

        self.camera = Camera::new(w as f32 / h as f32);
        let (bb_min, bb_max) = self.scene.bounding_box();
        self.camera.fit_to_bounds(bb_min, bb_max);

        let gpu = pollster::block_on(GpuRenderer::new(Arc::clone(&window), w, h))
            .expect("Failed to initialise GPU renderer");

        // ── egui-winit state ─────────────────────────────────────────────────
        let max_tex = gpu.device().limits().max_texture_dimension_2d as usize;
        self.egui_winit = Some(egui_winit::State::new(
            self.egui_ctx.clone(),
            egui::ViewportId::ROOT,
            window.as_ref(),
            Some(window.scale_factor() as f32),
            None,          // theme (None = follow system)
            Some(max_tex), // max_texture_side
        ));

        // ── egui-wgpu renderer ───────────────────────────────────────────────
        self.egui_renderer = Some(egui_wgpu::Renderer::new(
            gpu.device(),
            gpu.surface_format(),
            None,  // no depth buffer
            1,     // msaa samples
            false, // dithering
        ));

        self.gpu    = Some(gpu);
        self.window = Some(window);
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _id: WindowId,
        event: WindowEvent,
    ) {
        // Forward to egui first; if consumed skip camera/app handling
        let consumed = if let (Some(ew), Some(w)) =
            (self.egui_winit.as_mut(), self.window.as_ref())
        {
            ew.on_window_event(w, &event).consumed
        } else {
            false
        };

        match event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
            }
            WindowEvent::Resized(new_size) => {
                if let Some(gpu) = self.gpu.as_mut() {
                    gpu.resize(new_size.width, new_size.height);
                    self.camera.aspect = new_size.width as f32 / new_size.height as f32;
                }
            }
            WindowEvent::RedrawRequested => {
                self.render();
            }
            WindowEvent::MouseInput { state, button, .. } if !consumed => {
                let pressed = state == ElementState::Pressed;
                match button {
                    MouseButton::Left   => self.input.left_btn   = pressed,
                    MouseButton::Right  => self.input.right_btn  = pressed,
                    MouseButton::Middle => self.input.middle_btn = pressed,
                    _ => {}
                }
            }
            WindowEvent::CursorMoved { position, .. } if !consumed => {
                let cx = position.x as f32;
                let cy = position.y as f32;
                if let Some((lx, ly)) = self.last_cursor {
                    self.input.mouse_delta.0 += cx - lx;
                    self.input.mouse_delta.1 += cy - ly;
                }
                self.last_cursor = Some((cx, cy));
            }
            WindowEvent::MouseWheel { delta, .. } if !consumed => {
                let scroll = match delta {
                    winit::event::MouseScrollDelta::LineDelta(_, y) => y,
                    winit::event::MouseScrollDelta::PixelDelta(p) => p.y as f32 * 0.01,
                };
                self.input.scroll += scroll;
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }
}

// ──────────────────────────────────────────────────────────────────────────────
//  EXAMPLE SCENE  (port of Python main.py)
//
//  Python original:
//    box_1 = Box(center=(-12.5, 25, 0), bounds=25³) → intersection(gyroid_sheet)
//    box_2 = Box(center=( 12.5, 25, 0), bounds=25³) → subtraction(gyroid_sheet)
//    box_3 = Box(center=(   0,  25, 0), bounds=25³) → subtraction(box_1), copper
//    build_volume: box 100³ at (0, 50, 0)
// ──────────────────────────────────────────────────────────────────────────────

fn build_example_scene() -> Scene {
    let mut scene = Scene::new();

    // Reference ground plane at y = 0
    scene.add_ref_plane(0.0);

    // Axis gizmo at origin
    scene.add_gizmo(Vec3::ZERO, 5.0);

    // ── Gyroid sheet infill (shared CSG target for box_1 and box_2) ──────────
    let gyroid_idx = scene.add(
        ObjectBuilder::gyroid_sheet(10.0, 0.5)
            .material(Material::matte_white())
            .build(),
    );

    // ── box_1: red glass, intersected with gyroid sheet ──────────────────────
    let box_1 = scene.add(
        ObjectBuilder::box3(Vec3::splat(25.0))
            .at(Vec3::new(-12.5, 25.0, 0.0))
            .material(Material::red_glass())
            .intersect_with(gyroid_idx, 0.0)
            .build(),
    );

    // ── box_2: cyan glass, gyroid sheet subtracted (skeletal) ─────────────────
    let _box_2 = scene.add(
        ObjectBuilder::box3(Vec3::splat(25.0))
            .at(Vec3::new(12.5, 25.0, 0.0))
            .material(Material::cyan_glass())
            .subtract(gyroid_idx, 0.0)
            .build(),
    );

    // ── box_3: copper, box_1 subtracted (outer shell) ─────────────────────────
    // Note: Python also subtracts box_2, but the current GPU CSG supports one
    // partner per object; box_1 subtraction is the dominant visual element.
    scene.add(
        ObjectBuilder::box3(Vec3::splat(25.0))
            .at(Vec3::new(0.0, 25.0, 0.0))
            .material(Material::copper())
            .subtract(box_1, 0.0)
            .build(),
    );

    // ── Build volume outline (100³ at centre (0, 50, 0)) ─────────────────────
    scene.add(
        ObjectBuilder::box3(Vec3::splat(100.0))
            .at(Vec3::new(0.0, 50.0, 0.0))
            .material(
                Material::new(Vec3::new(0.9, 0.9, 0.9))
                    .roughness(0.95)
                    .alpha(0.04),
            )
            .build(),
    );

    scene
}
