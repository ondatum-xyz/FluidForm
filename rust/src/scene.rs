//! Scene management: collects geometry objects and builds GPU upload data.

use glam::{Quat, Vec3};
use crate::{
    geometry::{material::Material, Sdf},
    renderer::{
        gpu_renderer::{GpuCsgMode, GpuLight, GpuMaterial, GpuObject, GpuObjectType, GpuSceneUniforms},
    },
};

/// A light source in the scene.
#[derive(Debug, Clone)]
pub struct Light {
    pub position:  Vec3,
    pub color:     Vec3,
    pub intensity: f32,
    pub kind:      LightKind,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LightKind {
    Point,
    Directional,
}

impl Light {
    pub fn point(position: Vec3, color: Vec3, intensity: f32) -> Self {
        Self { position, color, intensity, kind: LightKind::Point }
    }

    pub fn directional(direction: Vec3, color: Vec3, intensity: f32) -> Self {
        Self { position: direction.normalize(), color, intensity, kind: LightKind::Directional }
    }

    pub fn to_gpu(&self) -> GpuLight {
        GpuLight {
            position:  self.position.to_array(),
            kind:      self.kind as u32,
            color:     self.color.to_array(),
            intensity: self.intensity,
        }
    }
}

// ──────────────────────────────────────────────────────────────────────────────
//  SCENE OBJECT DESCRIPTION
// ──────────────────────────────────────────────────────────────────────────────

/// High-level scene object descriptor. GPU-encodable via `to_gpu_object()`.
#[derive(Debug, Clone)]
pub struct SceneObject {
    pub kind:        SceneObjectKind,
    pub center:      Vec3,
    /// Quaternion [x, y, z, w]
    pub orientation: [f32; 4],
    pub material:    Material,
    pub csg_mode:    GpuCsgMode,
    pub csg_k:       f32,
    pub csg_partner: i32,
}

#[derive(Debug, Clone)]
pub enum SceneObjectKind {
    Sphere    { radius: f32 },
    Box3      { half_size: Vec3 },
    Torus     { major_r: f32, minor_r: f32 },
    Cylinder  { radius: f32, half_height: f32 },
    Capsule   { radius: f32, half_height: f32 },
    Plane     { normal: Vec3, offset: f32 },
    Gyroid    { period: f32, thickness: f32, sheet: bool },
    SchwarzP  { period: f32, thickness: f32, sheet: bool },
    SchwarzD  { period: f32, thickness: f32, sheet: bool },
    Lidinoid  { period: f32, thickness: f32, sheet: bool },
    Neovius   { period: f32, thickness: f32, sheet: bool },
}

impl SceneObject {
    fn type_id(&self) -> u32 {
        match &self.kind {
            SceneObjectKind::Sphere { .. }   => GpuObjectType::Sphere   as u32,
            SceneObjectKind::Box3 { .. }     => GpuObjectType::Box      as u32,
            SceneObjectKind::Torus { .. }    => GpuObjectType::Torus    as u32,
            SceneObjectKind::Cylinder { .. } => GpuObjectType::Cylinder as u32,
            SceneObjectKind::Capsule { .. }  => GpuObjectType::Capsule  as u32,
            SceneObjectKind::Plane { .. }    => GpuObjectType::Plane    as u32,
            SceneObjectKind::Gyroid { .. }   => GpuObjectType::Gyroid   as u32,
            SceneObjectKind::SchwarzP { .. } => GpuObjectType::SchwarzP as u32,
            SceneObjectKind::SchwarzD { .. } => GpuObjectType::SchwarzD as u32,
            SceneObjectKind::Lidinoid { .. } => GpuObjectType::Lidinoid as u32,
            SceneObjectKind::Neovius { .. }  => GpuObjectType::Neovius  as u32,
        }
    }

    fn params(&self) -> [f32; 4] {
        match &self.kind {
            SceneObjectKind::Sphere { radius } => [*radius, 0.0, 0.0, 0.0],
            SceneObjectKind::Box3 { half_size } => [half_size.x, half_size.y, half_size.z, 0.0],
            SceneObjectKind::Torus { major_r, minor_r } => [*major_r, *minor_r, 0.0, 0.0],
            SceneObjectKind::Cylinder { radius, half_height } => [*radius, *half_height, 0.0, 0.0],
            SceneObjectKind::Capsule { radius, half_height }  => [*radius, *half_height, 0.0, 0.0],
            SceneObjectKind::Plane { normal, offset } => [normal.x, normal.y, normal.z, *offset],
            SceneObjectKind::Gyroid { period, thickness, sheet }   => [*period, *thickness, *sheet as u32 as f32, 0.0],
            SceneObjectKind::SchwarzP { period, thickness, sheet } => [*period, *thickness, *sheet as u32 as f32, 0.0],
            SceneObjectKind::SchwarzD { period, thickness, sheet } => [*period, *thickness, *sheet as u32 as f32, 0.0],
            SceneObjectKind::Lidinoid { period, thickness, sheet } => [*period, *thickness, *sheet as u32 as f32, 0.0],
            SceneObjectKind::Neovius { period, thickness, sheet }  => [*period, *thickness, *sheet as u32 as f32, 0.0],
        }
    }

    pub fn to_gpu_object(&self) -> GpuObject {
        GpuObject {
            type_id:     self.type_id(),
            csg_mode:    self.csg_mode as u32,
            csg_k:       self.csg_k,
            csg_partner: self.csg_partner,
            center:      self.center.to_array(),
            _pad0:       0.0,
            orientation: self.orientation,
            params:      self.params(),
            material:    GpuMaterial::from(self.material),
        }
    }
}

// ──────────────────────────────────────────────────────────────────────────────
//  SCENE BUILDER
// ──────────────────────────────────────────────────────────────────────────────

pub struct Scene {
    pub objects: Vec<SceneObject>,
    pub lights:  Vec<Light>,

    // Render settings
    pub max_steps:    u32,
    pub hit_epsilon:  f32,
    pub over_relax:   f32,
    pub shadow_steps: u32,
    pub ambient:      Vec3,
}

impl Scene {
    pub fn new() -> Self {
        let mut scene = Self {
            objects: Vec::new(),
            lights:  Vec::new(),
            max_steps:    256,
            hit_epsilon:  0.001,
            over_relax:   1.2,
            shadow_steps: 64,
            ambient:      Vec3::new(0.05, 0.07, 0.12),
        };

        // Default three-point lighting rig
        scene.lights.push(Light::point(
            Vec3::new(4.0, 6.0, 4.0),
            Vec3::new(1.0, 0.95, 0.85),
            3.0,
        ));
        scene.lights.push(Light::directional(
            Vec3::new(-1.0, 0.5, -0.5),
            Vec3::new(0.4, 0.5, 0.7),
            0.8,
        ));
        scene.lights.push(Light::point(
            Vec3::new(-3.0, 2.0, -3.0),
            Vec3::new(0.6, 0.7, 1.0),
            1.2,
        ));

        scene
    }

    pub fn add(&mut self, obj: SceneObject) -> usize {
        let idx = self.objects.len();
        self.objects.push(obj);
        idx
    }

    pub fn add_light(&mut self, light: Light) {
        self.lights.push(light);
    }

    /// Build GPU-ready buffers.
    pub fn to_gpu(&self) -> (Vec<GpuObject>, Vec<GpuLight>, GpuSceneUniforms) {
        let gpu_objects: Vec<GpuObject> = self.objects.iter().map(|o| o.to_gpu_object()).collect();
        let gpu_lights: Vec<GpuLight> = self.lights.iter().map(|l| l.to_gpu()).collect();

        let uniforms = GpuSceneUniforms {
            num_objects:  gpu_objects.len() as u32,
            num_lights:   gpu_lights.len() as u32,
            max_steps:    self.max_steps,
            hit_epsilon:  self.hit_epsilon,
            over_relax:   self.over_relax,
            shadow_steps: self.shadow_steps,
            ambient:      self.ambient.to_array(),
            _pad:         0.0,
        };

        (gpu_objects, gpu_lights, uniforms)
    }

    /// Compute scene bounding box for camera fitting.
    pub fn bounding_box(&self) -> (Vec3, Vec3) {
        if self.objects.is_empty() {
            return (Vec3::splat(-1.0), Vec3::splat(1.0));
        }

        let mut bb_min = Vec3::splat(f32::MAX);
        let mut bb_max = Vec3::splat(f32::MIN_POSITIVE);

        for obj in &self.objects {
            // Estimate from center + rough size
            let r = match &obj.kind {
                SceneObjectKind::Sphere { radius } => Vec3::splat(*radius),
                SceneObjectKind::Box3 { half_size } => *half_size,
                SceneObjectKind::Torus { major_r, minor_r } => {
                    Vec3::new(major_r + minor_r, *minor_r, major_r + minor_r)
                }
                SceneObjectKind::Cylinder { radius, half_height } => {
                    Vec3::new(*radius, *half_height, *radius)
                }
                SceneObjectKind::Capsule { radius, half_height } => {
                    Vec3::new(*radius, half_height + radius, *radius)
                }
                _ => Vec3::splat(2.0), // conservative estimate for lattices / planes
            };
            bb_min = bb_min.min(obj.center - r);
            bb_max = bb_max.max(obj.center + r);
        }

        (bb_min, bb_max)
    }
}

impl Default for Scene {
    fn default() -> Self {
        Self::new()
    }
}

// ──────────────────────────────────────────────────────────────────────────────
//  SCENE HELPERS
// ──────────────────────────────────────────────────────────────────────────────

impl Scene {
    /// Add an RGB axis gizmo (three thin cylinders) at `center` with arm `scale`.
    ///
    /// Returns the indices of the X (red), Y (green), and Z (blue) cylinders.
    pub fn add_gizmo(&mut self, center: Vec3, scale: f32) -> [usize; 3] {
        let r = scale * 0.02;
        let h = scale * 0.5;

        // X axis – red, rotated 90° around Z so the cylinder aligns with X
        let ox = center + Vec3::new(h, 0.0, 0.0);
        let ix = self.add(
            ObjectBuilder::cylinder(r, scale)
                .at(ox)
                .rotate_z(std::f32::consts::FRAC_PI_2)
                .material(Material::new(Vec3::new(1.0, 0.1, 0.1)).metallic(0.8).roughness(0.3))
                .build(),
        );

        // Y axis – green, no rotation needed
        let oy = center + Vec3::new(0.0, h, 0.0);
        let iy = self.add(
            ObjectBuilder::cylinder(r, scale)
                .at(oy)
                .material(Material::new(Vec3::new(0.1, 1.0, 0.1)).metallic(0.8).roughness(0.3))
                .build(),
        );

        // Z axis – blue, rotated 90° around X so the cylinder aligns with Z
        let oz = center + Vec3::new(0.0, 0.0, h);
        let iz = self.add(
            ObjectBuilder::cylinder(r, scale)
                .at(oz)
                .rotate_x(std::f32::consts::FRAC_PI_2)
                .material(Material::new(Vec3::new(0.1, 0.3, 1.0)).metallic(0.8).roughness(0.3))
                .build(),
        );

        [ix, iy, iz]
    }

    /// Add a reference plane (flat checkerboard-patterned ground) at `y_offset`.
    ///
    /// Returns the plane object index. The checkerboard material is approximated
    /// as matte white; per-pixel checkerboard requires a shader extension.
    pub fn add_ref_plane(&mut self, y_offset: f32) -> usize {
        self.add(
            ObjectBuilder::plane(Vec3::Y, -y_offset)
                .material(Material::matte_white().roughness(0.9))
                .build(),
        )
    }
}

// ──────────────────────────────────────────────────────────────────────────────
//  SCENE BUILDER HELPERS (convenience API)
// ──────────────────────────────────────────────────────────────────────────────

/// Builder for constructing scene objects with a fluent API.
pub struct ObjectBuilder {
    kind:        SceneObjectKind,
    center:      Vec3,
    orientation: [f32; 4],
    material:    Material,
    csg_mode:    GpuCsgMode,
    csg_k:       f32,
    csg_partner: i32,
}

impl ObjectBuilder {
    pub fn sphere(radius: f32) -> Self {
        Self::new(SceneObjectKind::Sphere { radius })
    }

    pub fn box3(size: Vec3) -> Self {
        Self::new(SceneObjectKind::Box3 { half_size: size * 0.5 })
    }

    pub fn torus(major_r: f32, minor_r: f32) -> Self {
        Self::new(SceneObjectKind::Torus { major_r, minor_r })
    }

    pub fn cylinder(radius: f32, height: f32) -> Self {
        Self::new(SceneObjectKind::Cylinder { radius, half_height: height * 0.5 })
    }

    pub fn capsule(radius: f32, height: f32) -> Self {
        Self::new(SceneObjectKind::Capsule { radius, half_height: height * 0.5 })
    }

    pub fn plane(normal: Vec3, offset: f32) -> Self {
        Self::new(SceneObjectKind::Plane { normal: normal.normalize(), offset })
    }

    pub fn gyroid(period: f32, thickness: f32) -> Self {
        Self::new(SceneObjectKind::Gyroid { period, thickness, sheet: false })
    }

    pub fn gyroid_sheet(period: f32, thickness: f32) -> Self {
        Self::new(SceneObjectKind::Gyroid { period, thickness, sheet: true })
    }

    pub fn schwarz_p(period: f32, thickness: f32) -> Self {
        Self::new(SceneObjectKind::SchwarzP { period, thickness, sheet: false })
    }

    pub fn schwarz_d(period: f32, thickness: f32) -> Self {
        Self::new(SceneObjectKind::SchwarzD { period, thickness, sheet: false })
    }

    pub fn lidinoid(period: f32, thickness: f32) -> Self {
        Self::new(SceneObjectKind::Lidinoid { period, thickness, sheet: false })
    }

    pub fn neovius(period: f32, thickness: f32) -> Self {
        Self::new(SceneObjectKind::Neovius { period, thickness, sheet: false })
    }

    fn new(kind: SceneObjectKind) -> Self {
        Self {
            kind,
            center:      Vec3::ZERO,
            orientation: [0.0, 0.0, 0.0, 1.0],
            material:    Material::default(),
            csg_mode:    GpuCsgMode::None,
            csg_k:       0.0,
            csg_partner: -1,
        }
    }

    pub fn at(mut self, center: Vec3) -> Self {
        self.center = center;
        self
    }

    pub fn rotate(mut self, q: Quat) -> Self {
        self.orientation = q.to_array();
        self
    }

    pub fn rotate_x(self, radians: f32) -> Self {
        self.rotate(Quat::from_rotation_x(radians))
    }

    pub fn rotate_y(self, radians: f32) -> Self {
        self.rotate(Quat::from_rotation_y(radians))
    }

    pub fn rotate_z(self, radians: f32) -> Self {
        self.rotate(Quat::from_rotation_z(radians))
    }

    pub fn material(mut self, m: Material) -> Self {
        self.material = m;
        self
    }

    pub fn union_with(mut self, partner: usize, k: f32) -> Self {
        self.csg_mode = GpuCsgMode::Union;
        self.csg_k = k;
        self.csg_partner = partner as i32;
        self
    }

    pub fn subtract(mut self, partner: usize, k: f32) -> Self {
        self.csg_mode = GpuCsgMode::Subtraction;
        self.csg_k = k;
        self.csg_partner = partner as i32;
        self
    }

    pub fn intersect_with(mut self, partner: usize, k: f32) -> Self {
        self.csg_mode = GpuCsgMode::Intersection;
        self.csg_k = k;
        self.csg_partner = partner as i32;
        self
    }

    pub fn build(self) -> SceneObject {
        SceneObject {
            kind:        self.kind,
            center:      self.center,
            orientation: self.orientation,
            material:    self.material,
            csg_mode:    self.csg_mode,
            csg_k:       self.csg_k,
            csg_partner: self.csg_partner,
        }
    }
}
