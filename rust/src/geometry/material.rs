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

// ─────────────────────────────── TESTS ─────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    const EPS: f32 = 1e-5;

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() < EPS
    }

    // ── Constructor & builder ────────────────────────────────────────────────

    #[test]
    fn new_sets_color_and_defaults() {
        let m = Material::new(Vec3::new(1.0, 0.5, 0.0));
        assert!(approx(m.color[0], 1.0));
        assert!(approx(m.color[1], 0.5));
        assert!(approx(m.color[2], 0.0));
        assert!(approx(m.alpha, 1.0));
        assert!(approx(m.metallic, 0.0));
        assert!(approx(m.roughness, 0.5));
        assert!(approx(m.ior, 1.5));
        assert!(approx(m.emissivity, 0.0));
    }

    #[test]
    fn builder_chain_metallic_roughness() {
        let m = Material::new(Vec3::ONE).metallic(0.8).roughness(0.1);
        assert!(approx(m.metallic, 0.8));
        assert!(approx(m.roughness, 0.1));
    }

    #[test]
    fn builder_alpha() {
        let m = Material::new(Vec3::ONE).alpha(0.5);
        assert!(approx(m.alpha, 0.5));
    }

    #[test]
    fn builder_ior() {
        let m = Material::new(Vec3::ONE).ior(1.33);
        assert!(approx(m.ior, 1.33));
    }

    #[test]
    fn builder_emissive() {
        let m = Material::new(Vec3::ONE).emissive(Vec3::new(1.0, 0.8, 0.0), 2.5);
        assert!(approx(m.radiance[0], 1.0));
        assert!(approx(m.radiance[1], 0.8));
        assert!(approx(m.emissivity, 2.5));
    }

    // ── Default ──────────────────────────────────────────────────────────────

    #[test]
    fn default_is_matte_white() {
        let d = Material::default();
        let w = Material::matte_white();
        assert!(approx(d.color[0], w.color[0]));
        assert!(approx(d.metallic, w.metallic));
        assert!(approx(d.roughness, w.roughness));
    }

    // ── Preset materials ─────────────────────────────────────────────────────

    #[test]
    fn matte_white_color_near_white() {
        let m = Material::matte_white();
        assert!(m.color[0] > 0.8 && m.color[1] > 0.8 && m.color[2] > 0.8);
        assert!(approx(m.metallic, 0.0));
        assert!(approx(m.alpha, 1.0));
    }

    #[test]
    fn matte_black_color_near_black() {
        let m = Material::matte_black();
        assert!(m.color[0] < 0.1 && m.color[1] < 0.1 && m.color[2] < 0.1);
        assert!(m.roughness > 0.9);
    }

    #[test]
    fn glass_is_transparent() {
        let m = Material::glass();
        assert!(m.alpha < 0.5, "glass should be mostly transparent");
        assert!(approx(m.metallic, 0.0));
        assert!(m.ior > 1.4, "glass IOR > 1.4");
    }

    #[test]
    fn copper_is_metallic() {
        let m = Material::copper();
        assert!(approx(m.metallic, 1.0));
        assert!(m.roughness > 0.0 && m.roughness < 0.5);
        // Copper tint: more red than blue
        assert!(m.color[0] > m.color[2]);
    }

    #[test]
    fn gold_is_metallic() {
        let m = Material::gold();
        assert!(approx(m.metallic, 1.0));
        // Gold is yellow: red ≈ green > blue
        assert!(m.color[0] > m.color[2]);
    }

    #[test]
    fn stainless_steel_is_metallic() {
        let m = Material::stainless_steel();
        assert!(approx(m.metallic, 1.0));
        // Nearly grey
        assert!((m.color[0] - m.color[1]).abs() < 0.1);
    }

    #[test]
    fn red_glass_is_transparent_and_red() {
        let m = Material::red_glass();
        assert!(m.alpha < 0.5);
        assert!(m.color[0] > m.color[2]); // red > blue
    }

    #[test]
    fn vapor_has_low_opacity() {
        let m = Material::vapor();
        assert!(m.alpha < 0.3);
        assert!(approx(m.metallic, 0.0));
    }

    #[test]
    fn emissive_white_has_radiance_and_emissivity() {
        let m = Material::emissive_white(3.0);
        assert!(approx(m.emissivity, 1.0));
        assert!(approx(m.radiance[0], 3.0));
        assert!(approx(m.radiance[1], 3.0));
        assert!(approx(m.radiance[2], 3.0));
    }

    // ── GPU layout: Pod/Zeroable (bytemuck) ──────────────────────────────────

    #[test]
    fn material_pod_cast_roundtrip() {
        let m = Material::copper();
        let bytes = bytemuck::bytes_of(&m);
        let restored: &Material = bytemuck::from_bytes(bytes);
        assert!(approx(restored.metallic, m.metallic));
        assert!(approx(restored.color[0], m.color[0]));
    }

    #[test]
    fn material_has_expected_size() {
        // 3(color)+1(alpha)+1(metallic)+1(roughness)+1(ior)+1(diffusivity)+1(emissivity)
        // +3(radiance)+1(_pad) = 13 f32 = 52 bytes
        assert_eq!(std::mem::size_of::<Material>(), 52);
    }
}
