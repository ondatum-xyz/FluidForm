use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use serde::{Deserialize, Serialize};

/// PBR material matching the Python implementation's Material struct.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, Serialize, Deserialize)]
pub struct Material {
    /// Diffuse color (RGB)
    pub color: [f32; 3],
    /// Opacity (0=transparent, 1=opaque)
    pub alpha: f32,
    /// Metallic factor (0=dielectric, 1=metallic mirror)
    pub metallic: f32,
    /// Roughness (0=perfectly smooth, 1=fully rough)
    pub roughness: f32,
    /// Index of refraction (e.g. 1.5 for glass)
    pub ior: f32,
    /// Diffusivity for subsurface scattering approximation
    pub diffusivity: f32,
    /// Emissivity multiplier
    pub emissivity: f32,
    /// Emission color (RGB)
    pub radiance: [f32; 3],
    /// Padding to 16-byte alignment for GPU upload
    pub _pad: f32,
}

impl Default for Material {
    fn default() -> Self {
        Self::matte_white()
    }
}

impl Material {
    pub fn new(color: Vec3) -> Self {
        Self {
            color: color.to_array(),
            alpha: 1.0,
            metallic: 0.0,
            roughness: 0.5,
            ior: 1.5,
            diffusivity: 1.0,
            emissivity: 0.0,
            radiance: [0.0; 3],
            _pad: 0.0,
        }
    }

    pub fn color(mut self, r: f32, g: f32, b: f32) -> Self {
        self.color = [r, g, b];
        self
    }

    pub fn alpha(mut self, a: f32) -> Self {
        self.alpha = a;
        self
    }

    pub fn metallic(mut self, m: f32) -> Self {
        self.metallic = m;
        self
    }

    pub fn roughness(mut self, r: f32) -> Self {
        self.roughness = r;
        self
    }

    pub fn ior(mut self, ior: f32) -> Self {
        self.ior = ior;
        self
    }

    pub fn emissive(mut self, radiance: Vec3, emissivity: f32) -> Self {
        self.radiance = radiance.to_array();
        self.emissivity = emissivity;
        self
    }

    // --- Preset materials matching Python Library ---

    pub fn matte_white() -> Self {
        Self::new(Vec3::new(0.9, 0.9, 0.9))
    }

    pub fn matte_black() -> Self {
        Self::new(Vec3::new(0.05, 0.05, 0.05)).roughness(0.95)
    }

    pub fn red_glass() -> Self {
        Self::new(Vec3::new(0.8, 0.1, 0.1))
            .alpha(0.35)
            .metallic(0.0)
            .roughness(0.05)
            .ior(1.5)
    }

    pub fn cyan_glass() -> Self {
        Self::new(Vec3::new(0.1, 0.8, 0.8))
            .alpha(0.35)
            .metallic(0.0)
            .roughness(0.05)
            .ior(1.5)
    }

    pub fn glass() -> Self {
        Self::new(Vec3::new(0.95, 0.95, 1.0))
            .alpha(0.1)
            .metallic(0.0)
            .roughness(0.02)
            .ior(1.52)
    }

    pub fn copper() -> Self {
        Self::new(Vec3::new(0.95, 0.64, 0.54))
            .metallic(1.0)
            .roughness(0.2)
    }

    pub fn gold() -> Self {
        Self::new(Vec3::new(1.0, 0.84, 0.0))
            .metallic(1.0)
            .roughness(0.15)
    }

    pub fn stainless_steel() -> Self {
        Self::new(Vec3::new(0.8, 0.8, 0.82))
            .metallic(1.0)
            .roughness(0.25)
    }

    pub fn vapor() -> Self {
        Self::new(Vec3::new(0.7, 0.85, 1.0))
            .alpha(0.15)
            .metallic(0.0)
            .roughness(0.8)
            .ior(1.0003)
    }

    pub fn emissive_white(intensity: f32) -> Self {
        let mut m = Self::matte_white();
        m.radiance = [intensity; 3];
        m.emissivity = 1.0;
        m
    }
}
