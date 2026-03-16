// FluidForm Sphere Tracing Compute Shader
// Implements the same algorithm as SceneRenderer.py's GPU ray-marching kernel.
//
// Each workgroup thread processes one pixel.
// SDF scene is encoded as a flat array of GpuObjects.

// ─────────────────────── STRUCTS ────────────────────────────────────────────

struct CameraUniform {
    position:    vec3<f32>,
    _pad0:       f32,
    forward:     vec3<f32>,
    _pad1:       f32,
    right:       vec3<f32>,
    half_width:  f32,
    up:          vec3<f32>,
    half_height: f32,
    resolution:  vec2<f32>,
    _pad2:       vec2<f32>,
}

struct Material {
    color:       vec3<f32>,
    alpha:       f32,
    metallic:    f32,
    roughness:   f32,
    ior:         f32,
    diffusivity: f32,
    emissivity:  f32,
    radiance:    vec3<f32>,
    _pad:        f32,
}

// Object type IDs
const OBJ_SPHERE:    u32 = 0u;
const OBJ_BOX:       u32 = 1u;
const OBJ_TORUS:     u32 = 2u;
const OBJ_CYLINDER:  u32 = 3u;
const OBJ_CAPSULE:   u32 = 4u;
const OBJ_PLANE:     u32 = 5u;
const OBJ_GYROID:    u32 = 6u;
const OBJ_SCHWARZP:  u32 = 7u;
const OBJ_SCHWARZD:  u32 = 8u;
const OBJ_LIDINOID:  u32 = 9u;
const OBJ_NEOVIUS:   u32 = 10u;

// CSG mode IDs
const CSG_NONE:  u32 = 0u;
const CSG_UNION: u32 = 1u;
const CSG_SUB:   u32 = 2u;
const CSG_INTER: u32 = 3u;

struct GpuObject {
    type_id:       u32,
    csg_mode:      u32,
    csg_k:         f32,
    csg_partner:   i32,   // index of partner object for CSG (-1 = none)
    center:        vec3<f32>,
    _pad0:         f32,
    // orientation quaternion [x, y, z, w]
    orientation:   vec4<f32>,
    // type-specific parameters: radius, half-extents, etc.
    params:        vec4<f32>,
    material:      Material,
}

struct Light {
    position:  vec3<f32>,
    kind:      u32,       // 0 = point, 1 = directional
    color:     vec3<f32>,
    intensity: f32,
}

struct SceneUniforms {
    num_objects:    u32,
    num_lights:     u32,
    max_steps:      u32,
    hit_epsilon:    f32,
    over_relax:     f32,
    shadow_steps:   u32,
    ambient:        vec3<f32>,
    _pad:           f32,
}

// ─────────────────────── BINDINGS ───────────────────────────────────────────

@group(0) @binding(0) var<uniform>                 camera:   CameraUniform;
@group(0) @binding(1) var<uniform>                 scene:    SceneUniforms;
@group(0) @binding(2) var<storage, read>           objects:  array<GpuObject>;
@group(0) @binding(3) var<storage, read>           lights:   array<Light>;
@group(0) @binding(4) var<storage, read_write>     output:   array<u32>; // RGBA8 packed

// ─────────────────────── SDF PRIMITIVES ─────────────────────────────────────

fn sdf_sphere(p: vec3<f32>, r: f32) -> f32 {
    return length(p) - r;
}

fn sdf_box(p: vec3<f32>, hs: vec3<f32>) -> f32 {
    let q = abs(p) - hs;
    return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
}

fn sdf_torus(p: vec3<f32>, major_r: f32, minor_r: f32) -> f32 {
    let q = vec2<f32>(length(p.xz) - major_r, p.y);
    return length(q) - minor_r;
}

fn sdf_cylinder(p: vec3<f32>, radius: f32, hh: f32) -> f32 {
    let d = vec2<f32>(length(p.xz) - radius, abs(p.y) - hh);
    return min(max(d.x, d.y), 0.0) + length(max(d, vec2<f32>(0.0)));
}

fn sdf_capsule(p: vec3<f32>, radius: f32, hh: f32) -> f32 {
    let y = clamp(p.y, -hh, hh);
    return length(vec3<f32>(p.x, p.y - y, p.z)) - radius;
}

fn sdf_plane(p: vec3<f32>, normal: vec3<f32>, offset: f32) -> f32 {
    return dot(p, normal) + offset;
}

const PI: f32 = 3.14159265359;

fn sdf_gyroid(p: vec3<f32>, period: f32, thickness: f32, mode: u32) -> f32 {
    let s = 2.0 * PI / period;
    let q = p * s;
    let f = sin(q.x)*cos(q.y) + sin(q.y)*cos(q.z) + sin(q.z)*cos(q.x);
    if mode == 0u { // skeletal
        return abs(f) - thickness;
    } else {        // sheet
        return -abs(f) + thickness;
    }
}

fn sdf_schwarz_p(p: vec3<f32>, period: f32, thickness: f32, mode: u32) -> f32 {
    let s = 2.0 * PI / period;
    let q = p * s;
    let f = cos(q.x) + cos(q.y) + cos(q.z);
    if mode == 0u {
        return abs(f) - thickness;
    } else {
        return -abs(f) + thickness;
    }
}

fn sdf_schwarz_d(p: vec3<f32>, period: f32, thickness: f32, mode: u32) -> f32 {
    let s = 2.0 * PI / period;
    let q = p * s;
    let f = sin(q.x)*sin(q.y)*sin(q.z)
          + sin(q.x)*cos(q.y)*cos(q.z)
          + cos(q.x)*sin(q.y)*cos(q.z)
          + cos(q.x)*cos(q.y)*sin(q.z);
    if mode == 0u {
        return abs(f) - thickness;
    } else {
        return -abs(f) + thickness;
    }
}

fn sdf_lidinoid(p: vec3<f32>, period: f32, thickness: f32, mode: u32) -> f32 {
    let s = 2.0 * PI / period;
    let q = p * s;
    let a = 0.5 * (sin(2.0*q.x)*cos(q.y)*sin(q.z)
                 + sin(2.0*q.y)*cos(q.z)*sin(q.x)
                 + sin(2.0*q.z)*cos(q.x)*sin(q.y));
    let b = 0.5 * (cos(2.0*q.x)*cos(2.0*q.y)
                 + cos(2.0*q.y)*cos(2.0*q.z)
                 + cos(2.0*q.z)*cos(2.0*q.x));
    let f = a - b + 0.15;
    if mode == 0u {
        return abs(f) - thickness;
    } else {
        return -abs(f) + thickness;
    }
}

fn sdf_neovius(p: vec3<f32>, period: f32, thickness: f32, mode: u32) -> f32 {
    let s = 2.0 * PI / period;
    let q = p * s;
    let f = 3.0*(cos(q.x)+cos(q.y)+cos(q.z)) + 4.0*cos(q.x)*cos(q.y)*cos(q.z);
    if mode == 0u {
        return abs(f) - thickness;
    } else {
        return -abs(f) + thickness;
    }
}

// ─────────────────────── QUATERNION UTILS ───────────────────────────────────

fn quat_rotate_inv(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    // Inverse rotation: q_inv * v  (conjugate of q applied)
    let q_inv = vec4<f32>(-q.xyz, q.w);
    return quat_rotate(q_inv, v);
}

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

// ─────────────────────── OBJECT SDF DISPATCH ────────────────────────────────

fn eval_object_sdf(obj_idx: u32, world_p: vec3<f32>) -> f32 {
    let obj = objects[obj_idx];
    // Transform to local space
    let local_p = quat_rotate_inv(obj.orientation, world_p - obj.center);
    let p = obj.params;

    switch obj.type_id {
        case OBJ_SPHERE:   { return sdf_sphere(local_p, p.x); }
        case OBJ_BOX:      { return sdf_box(local_p, p.xyz); }
        case OBJ_TORUS:    { return sdf_torus(local_p, p.x, p.y); }
        case OBJ_CYLINDER: { return sdf_cylinder(local_p, p.x, p.y); }
        case OBJ_CAPSULE:  { return sdf_capsule(local_p, p.x, p.y); }
        case OBJ_PLANE:    { return sdf_plane(local_p, normalize(p.xyz), p.w); }
        case OBJ_GYROID:   { return sdf_gyroid(local_p, p.x, p.y, u32(p.z)); }
        case OBJ_SCHWARZP: { return sdf_schwarz_p(local_p, p.x, p.y, u32(p.z)); }
        case OBJ_SCHWARZD: { return sdf_schwarz_d(local_p, p.x, p.y, u32(p.z)); }
        case OBJ_LIDINOID: { return sdf_lidinoid(local_p, p.x, p.y, u32(p.z)); }
        case OBJ_NEOVIUS:  { return sdf_neovius(local_p, p.x, p.y, u32(p.z)); }
        default:           { return 1e6; }
    }
}

// ─────────────────────── SCENE SDF ──────────────────────────────────────────

fn smooth_min(a: f32, b: f32, k: f32) -> f32 {
    if k < 0.00001 {
        return min(a, b);
    }
    let h = clamp(0.5 + 0.5*(b-a)/k, 0.0, 1.0);
    return mix(b, a, h) - k*h*(1.0-h);
}

fn smooth_max(a: f32, b: f32, k: f32) -> f32 {
    return -smooth_min(-a, -b, k);
}

struct SdfResult {
    dist:    f32,
    obj_idx: u32,
}

fn scene_sdf(p: vec3<f32>) -> SdfResult {
    var best = SdfResult(1e9, 0u);

    for (var i = 0u; i < scene.num_objects; i++) {
        let obj = objects[i];
        var d = eval_object_sdf(i, p);

        // Apply CSG with partner
        if obj.csg_partner >= 0 {
            let partner_d = eval_object_sdf(u32(obj.csg_partner), p);
            switch obj.csg_mode {
                case CSG_UNION: { d = smooth_min(d, partner_d, obj.csg_k); }
                case CSG_SUB:   { d = smooth_max(d, -partner_d, obj.csg_k); }
                case CSG_INTER: { d = smooth_max(d, partner_d, obj.csg_k); }
                default: {}
            }
        }

        if d < best.dist {
            best.dist = d;
            best.obj_idx = i;
        }
    }
    return best;
}

// ─────────────────────── NORMALS ────────────────────────────────────────────

fn scene_normal(p: vec3<f32>) -> vec3<f32> {
    let eps = 0.0001;
    let dx = scene_sdf(p + vec3<f32>(eps, 0.0, 0.0)).dist - scene_sdf(p - vec3<f32>(eps, 0.0, 0.0)).dist;
    let dy = scene_sdf(p + vec3<f32>(0.0, eps, 0.0)).dist - scene_sdf(p - vec3<f32>(0.0, eps, 0.0)).dist;
    let dz = scene_sdf(p + vec3<f32>(0.0, 0.0, eps)).dist - scene_sdf(p - vec3<f32>(0.0, 0.0, eps)).dist;
    return normalize(vec3<f32>(dx, dy, dz));
}

// ─────────────────────── SPHERE TRACING ─────────────────────────────────────

struct TraceResult {
    hit:     bool,
    t:       f32,
    obj_idx: u32,
    steps:   u32,
}

fn sphere_trace(ray_o: vec3<f32>, ray_d: vec3<f32>) -> TraceResult {
    var t: f32 = 0.001;
    var prev_d: f32 = 1e9;

    for (var step = 0u; step < scene.max_steps; step++) {
        let p = ray_o + ray_d * t;
        let res = scene_sdf(p);
        let d = res.dist;

        if d < scene.hit_epsilon {
            return TraceResult(true, t, res.obj_idx, step);
        }

        // Over-relaxation when far from surface
        var step_size: f32 = d;
        if d > 1.0 {
            step_size = d * scene.over_relax;
        }

        t += step_size;
        if t > 1000.0 {
            break;
        }
        prev_d = d;
    }
    return TraceResult(false, t, 0u, scene.max_steps);
}

// ─────────────────────── SOFT SHADOW ────────────────────────────────────────

fn soft_shadow(ray_o: vec3<f32>, ray_d: vec3<f32>, max_t: f32) -> f32 {
    var t: f32 = 0.01;
    var shadow: f32 = 1.0;

    for (var step = 0u; step < scene.shadow_steps; step++) {
        let d = scene_sdf(ray_o + ray_d * t).dist;
        if d < 0.0001 {
            return 0.0;
        }
        shadow = min(shadow, 8.0 * d / t);
        t += d;
        if t > max_t {
            break;
        }
    }
    return clamp(shadow, 0.0, 1.0);
}

// ─────────────────────── FRESNEL ────────────────────────────────────────────

fn fresnel_schlick(cos_theta: f32, f0: f32) -> f32 {
    return f0 + (1.0 - f0) * pow(1.0 - cos_theta, 5.0);
}

// ─────────────────────── SHADING ────────────────────────────────────────────

fn shade(p: vec3<f32>, normal: vec3<f32>, ray_d: vec3<f32>, mat: Material) -> vec3<f32> {
    var color = vec3<f32>(0.0);

    // Ambient
    color += scene.ambient * mat.color;

    let view_dir = -ray_d;

    for (var li = 0u; li < scene.num_lights; li++) {
        let light = lights[li];
        var light_dir: vec3<f32>;
        var light_dist: f32;

        if light.kind == 0u {
            // Point light
            let lv = light.position - p;
            light_dist = length(lv);
            light_dir = lv / light_dist;
        } else {
            // Directional light
            light_dir = normalize(light.position);
            light_dist = 1000.0;
        }

        let ndotl = max(dot(normal, light_dir), 0.0);
        if ndotl <= 0.0 {
            continue;
        }

        let shadow = soft_shadow(p + normal * 0.002, light_dir, light_dist);
        let irradiance = light.color * light.intensity * ndotl * shadow;

        // Diffuse (Lambertian)
        let diffuse = mat.color * irradiance * (1.0 - mat.metallic) * mat.diffusivity;

        // Specular (Blinn-Phong approximation for roughness)
        let half_v = normalize(light_dir + view_dir);
        let ndoth = max(dot(normal, half_v), 0.0);
        let shininess = pow(2.0, (1.0 - mat.roughness) * 10.0);
        let spec_strength = pow(ndoth, shininess);

        // Fresnel
        let f0 = mix(0.04, 1.0, mat.metallic);
        let fresnel = fresnel_schlick(max(dot(normal, view_dir), 0.0), f0);

        let specular = mix(vec3<f32>(1.0), mat.color, mat.metallic) * spec_strength * fresnel * irradiance;

        color += diffuse + specular;
    }

    // Emission
    color += mat.radiance * mat.emissivity;

    return color;
}

// ─────────────────────── PACK RGBA ──────────────────────────────────────────

fn pack_rgba8(c: vec3<f32>) -> u32 {
    let r = u32(clamp(c.r, 0.0, 1.0) * 255.0);
    let g = u32(clamp(c.g, 0.0, 1.0) * 255.0);
    let b = u32(clamp(c.b, 0.0, 1.0) * 255.0);
    let a = 255u;
    return (a << 24u) | (b << 16u) | (g << 8u) | r;
}

fn uncharted2_tonemap(x: vec3<f32>) -> vec3<f32> {
    let A = 0.15; let B = 0.50; let C = 0.10;
    let D = 0.20; let E = 0.02; let F = 0.30;
    return ((x*(A*x+C*B)+D*E)/(x*(A*x+B)+D*F))-E/F;
}

fn tonemap(c: vec3<f32>) -> vec3<f32> {
    let exposed = c * 1.0;
    let curr = uncharted2_tonemap(exposed);
    let white = uncharted2_tonemap(vec3<f32>(11.2));
    return pow(curr / white, vec3<f32>(1.0/2.2)); // gamma correction
}

// ─────────────────────── MAIN KERNEL ────────────────────────────────────────

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let width  = u32(camera.resolution.x);
    let height = u32(camera.resolution.y);

    if gid.x >= width || gid.y >= height {
        return;
    }

    // NDC [-1, 1]
    let u = (f32(gid.x) + 0.5) / f32(width)  * 2.0 - 1.0;
    let v = 1.0 - (f32(gid.y) + 0.5) / f32(height) * 2.0;

    // Generate primary ray
    let ray_o = camera.position;
    let ray_d = normalize(
        camera.forward
        + camera.right   * (u * camera.half_width)
        + camera.up      * (v * camera.half_height)
    );

    var pixel_color = vec3<f32>(0.05, 0.07, 0.12); // background

    let trace = sphere_trace(ray_o, ray_d);

    if trace.hit {
        let hit_p  = ray_o + ray_d * trace.t;
        let normal = scene_normal(hit_p);
        let mat    = objects[trace.obj_idx].material;

        var surface_color = shade(hit_p, normal, ray_d, mat);

        // Metallic reflection (one bounce)
        if mat.metallic > 0.05 {
            let refl_dir = reflect(ray_d, normal);
            let refl_trace = sphere_trace(hit_p + normal * 0.002, refl_dir);
            if refl_trace.hit {
                let rp = hit_p + refl_dir * refl_trace.t;
                let rn = scene_normal(rp);
                let rm = objects[refl_trace.obj_idx].material;
                let refl_color = shade(rp, rn, refl_dir, rm);
                let f0 = mix(0.04, 1.0, mat.metallic);
                let fresnel = fresnel_schlick(max(dot(normal, -ray_d), 0.0), f0);
                surface_color = mix(surface_color, refl_color, fresnel * mat.metallic);
            }
        }

        // Alpha blending for transparent materials
        surface_color = mix(pixel_color, surface_color, mat.alpha);
        pixel_color = surface_color;
    }

    pixel_color = tonemap(pixel_color);

    let pixel_idx = gid.y * width + gid.x;
    output[pixel_idx] = pack_rgba8(pixel_color);
}
