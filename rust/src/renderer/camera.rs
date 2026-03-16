//! Orbit camera matching SceneRenderer.py's camera system.

use glam::{Mat4, Vec3};
use std::f32::consts::PI;

#[derive(Debug, Clone)]
pub struct Camera {
    /// Orbit target point
    pub target: Vec3,
    /// Spherical coords (theta = azimuth, phi = elevation)
    pub theta: f32,
    pub phi: f32,
    /// Distance from target
    pub distance: f32,
    /// Vertical FOV in radians
    pub fov: f32,
    /// Aspect ratio (width / height)
    pub aspect: f32,
    /// Near/far clip planes
    pub near: f32,
    pub far: f32,
}

impl Camera {
    pub fn new(aspect: f32) -> Self {
        Self {
            target: Vec3::ZERO,
            theta: 0.5,
            phi: 0.4,
            distance: 5.0,
            fov: 60.0_f32.to_radians(),
            aspect,
            near: 0.01,
            far: 1000.0,
        }
    }

    /// Camera position in world space.
    pub fn position(&self) -> Vec3 {
        let x = self.distance * self.phi.cos() * self.theta.sin();
        let y = self.distance * self.phi.sin();
        let z = self.distance * self.phi.cos() * self.theta.cos();
        self.target + Vec3::new(x, y, z)
    }

    pub fn view_matrix(&self) -> Mat4 {
        let pos = self.position();
        let up = if self.phi.abs() > PI * 0.48 {
            Vec3::X
        } else {
            Vec3::Y
        };
        Mat4::look_at_rh(pos, self.target, up)
    }

    pub fn projection_matrix(&self) -> Mat4 {
        Mat4::perspective_rh(self.fov, self.aspect, self.near, self.far)
    }

    /// Orbit: delta_theta (horizontal), delta_phi (vertical).
    pub fn orbit(&mut self, dt: f32, dp: f32) {
        self.theta += dt;
        self.phi = (self.phi + dp).clamp(-PI * 0.49, PI * 0.49);
    }

    /// Pan: shift target in camera-local XY plane.
    pub fn pan(&mut self, dx: f32, dy: f32) {
        let right = Vec3::new(self.theta.cos(), 0.0, -self.theta.sin());
        let up = Vec3::new(
            -self.phi.sin() * self.theta.sin(),
            self.phi.cos(),
            -self.phi.sin() * self.theta.cos(),
        );
        self.target += right * dx + up * dy;
    }

    pub fn zoom(&mut self, delta: f32) {
        self.distance = (self.distance * (1.0 - delta * 0.1)).clamp(0.1, 500.0);
    }

    /// Fit camera to a bounding box.
    pub fn fit_to_bounds(&mut self, bb_min: Vec3, bb_max: Vec3) {
        self.target = (bb_min + bb_max) * 0.5;
        let radius = (bb_max - bb_min).length() * 0.5;
        self.distance = radius / (self.fov * 0.5).sin() * 1.5;
    }

    /// Generate ray origin and direction for pixel (u, v) in NDC [-1, 1].
    pub fn ray(&self, u: f32, v: f32) -> (Vec3, Vec3) {
        let pos = self.position();
        let forward = (self.target - pos).normalize_or_zero();
        let right = forward.cross(Vec3::Y).normalize_or_zero();
        let up = right.cross(forward);

        let half_h = (self.fov * 0.5).tan();
        let half_w = half_h * self.aspect;

        let dir = (forward + right * (u * half_w) + up * (v * half_h)).normalize_or_zero();
        (pos, dir)
    }

    /// Build a GPU camera uniform matching the WGSL CameraUniform struct.
    pub fn to_gpu_uniform(&self, width: u32, height: u32) -> GpuCameraUniform {
        let pos = self.position();
        let forward = (self.target - pos).normalize_or_zero();
        let right = forward.cross(Vec3::Y).normalize_or_zero();
        let up = right.cross(forward);
        let half_h = (self.fov * 0.5).tan();
        let half_w = half_h * self.aspect;

        GpuCameraUniform {
            position: pos.to_array(),
            _pad0: 0.0,
            forward: forward.to_array(),
            _pad1: 0.0,
            right: right.to_array(),
            half_width: half_w,
            up: up.to_array(),
            half_height: half_h,
            resolution: [width as f32, height as f32],
            _pad2: [0.0; 2],
        }
    }
}

/// Camera data laid out for GPU upload. Must match WGSL struct layout (16-byte aligned).
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuCameraUniform {
    pub position: [f32; 3],
    pub _pad0: f32,
    pub forward: [f32; 3],
    pub _pad1: f32,
    pub right: [f32; 3],
    pub half_width: f32,
    pub up: [f32; 3],
    pub half_height: f32,
    pub resolution: [f32; 2],
    pub _pad2: [f32; 2],
}

/// Per-frame input state for camera manipulation.
#[derive(Default)]
pub struct CameraInput {
    pub mouse_delta: (f32, f32),
    pub scroll: f32,
    pub left_btn: bool,
    pub right_btn: bool,
    pub middle_btn: bool,
}
