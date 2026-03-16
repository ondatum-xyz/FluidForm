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

mod acceleration;
mod export;
mod fluid;
mod geometry;
mod renderer;
mod rocket;
mod scene;

use std::sync::Arc;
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
use scene::{Light, ObjectBuilder, Scene};
use geometry::material::Material;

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
    window:   Option<Arc<Window>>,
    gpu:      Option<GpuRenderer>,
    camera:   Camera,
    input:    CameraInput,
    scene:    Scene,
    last_cursor: Option<(f32, f32)>,
}

impl App {
    fn new() -> Self {
        let scene = build_example_scene();
        Self {
            window:   None,
            gpu:      None,
            camera:   Camera::new(16.0 / 9.0),
            input:    CameraInput::default(),
            scene,
            last_cursor: None,
        }
    }

    fn render(&mut self) {
        let gpu = match self.gpu.as_ref() {
            Some(g) => g,
            None => return,
        };

        // Update camera from input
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

        // Build GPU data
        let cam_uniform = self.camera.to_gpu_uniform(gpu.width(), gpu.height());
        let (gpu_objects, gpu_lights, scene_uniform) = self.scene.to_gpu();

        if let Err(e) = gpu.render_frame(&cam_uniform, &scene_uniform, &gpu_objects, &gpu_lights) {
            log::error!("Render error: {e}");
        }

        // Request next frame
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }
}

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

        self.gpu = Some(gpu);
        self.window = Some(window);
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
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
            WindowEvent::MouseInput { state, button, .. } => {
                let pressed = state == ElementState::Pressed;
                match button {
                    MouseButton::Left   => self.input.left_btn   = pressed,
                    MouseButton::Right  => self.input.right_btn  = pressed,
                    MouseButton::Middle => self.input.middle_btn = pressed,
                    _ => {}
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                let cx = position.x as f32;
                let cy = position.y as f32;
                if let Some((lx, ly)) = self.last_cursor {
                    self.input.mouse_delta.0 += cx - lx;
                    self.input.mouse_delta.1 += cy - ly;
                }
                self.last_cursor = Some((cx, cy));
            }
            WindowEvent::MouseWheel { delta, .. } => {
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
//  EXAMPLE SCENE
// ──────────────────────────────────────────────────────────────────────────────

fn build_example_scene() -> Scene {
    let mut scene = Scene::new();

    // Ground plane
    scene.add(
        ObjectBuilder::plane(Vec3::Y, 1.0)
            .material(Material::matte_white().roughness(0.9))
            .build(),
    );

    // Central gyroid lattice sphere (gyroid intersected with sphere)
    let sphere_idx = scene.add(
        ObjectBuilder::sphere(1.5)
            .at(Vec3::new(0.0, 0.5, 0.0))
            .material(Material::copper())
            .build(),
    );

    scene.add(
        ObjectBuilder::gyroid(0.8, 0.08)
            .at(Vec3::new(0.0, 0.5, 0.0))
            .material(Material::copper())
            .intersect_with(sphere_idx, 0.0)
            .build(),
    );

    // Glass sphere
    scene.add(
        ObjectBuilder::sphere(0.6)
            .at(Vec3::new(2.2, -0.4, 0.0))
            .material(Material::glass())
            .build(),
    );

    // Gold torus
    scene.add(
        ObjectBuilder::torus(0.8, 0.25)
            .at(Vec3::new(-2.5, -0.75, 0.3))
            .material(Material::gold())
            .build(),
    );

    // Schwarz-P lattice box
    let box_idx = scene.add(
        ObjectBuilder::box3(Vec3::new(1.6, 1.6, 1.6))
            .at(Vec3::new(0.0, -0.2, 3.0))
            .material(Material::stainless_steel())
            .build(),
    );

    scene.add(
        ObjectBuilder::schwarz_p(0.6, 0.1)
            .at(Vec3::new(0.0, -0.2, 3.0))
            .material(Material::stainless_steel())
            .intersect_with(box_idx, 0.0)
            .build(),
    );

    // Smooth union: two capsules blended together
    let cap_a = scene.add(
        ObjectBuilder::capsule(0.3, 1.2)
            .at(Vec3::new(-1.8, -0.2, -2.5))
            .material(Material::red_glass())
            .build(),
    );

    scene.add(
        ObjectBuilder::capsule(0.3, 1.2)
            .at(Vec3::new(-1.0, -0.2, -2.5))
            .material(Material::cyan_glass())
            .union_with(cap_a, 0.4)
            .build(),
    );

    scene
}
