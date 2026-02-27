# SceneRenderer Optimization Guide

## Executive Summary

Your SceneRenderer implements a sophisticated deferred rendering pipeline with sphere tracing for signed distance fields (SDFs). Based on analysis of your codebase, here are the key optimization opportunities organized by impact level.

---

## Critical Optimizations (Highest Impact)

### 1. **Implement Proper BVH (Bounding Volume Hierarchy)**

**Current Issue:** Your BVH implementation creates nodes but doesn't actually traverse them in the SDF evaluation.

**Impact:** O(N) → O(log N) object queries per ray march step

```python
@ti.func
def scene_sdf_with_id(self, p, show_refs: ti.i32):
    """Current implementation loops through ALL objects"""
    min_dist = 1e10
    target_id = -1
    
    for i in ti.static(range(len(self.objects))):  # O(N) - SLOW!
        obj = self.objects[i]
        # ... check every object
```

**Optimized Implementation:**

```python
@ti.func
def scene_sdf_with_id_bvh(self, p, show_refs: ti.i32):
    """Proper BVH traversal using stack-based iteration"""
    min_dist = 1e10
    target_id = -1
    
    if self.num_bvh_nodes == 0:
        # Fallback to linear scan
        return self.scene_sdf_with_id_linear(p, show_refs)
    
    # Stack-based traversal (no recursion in Taichi)
    stack_ptr = 0
    stack = ti.Vector([self.root_idx[None], -1, -1, -1, -1, -1, -1, -1])  # Max depth 8
    
    while stack_ptr >= 0:
        node_idx = stack[stack_ptr]
        stack_ptr -= 1
        
        if node_idx == -1:
            continue
            
        node = self.bvh_nodes[node_idx]
        
        # AABB check - skip entire subtree if ray doesn't intersect
        if not self.point_in_aabb(p, node.min, node.max):
            continue
        
        # Leaf node - evaluate object
        if node.obj_id != -1:
            obj_id = node.obj_id
            obj = self.obj_buffer[obj_id]
            
            # Check if reference and should be shown
            if show_refs or obj.is_ref == 0:
                d = self.evaluate_single_sdf(obj_id, p)
                if d < min_dist:
                    min_dist = d
                    target_id = obj_id
        else:
            # Internal node - push children onto stack
            if node.right != -1:
                stack_ptr += 1
                stack[stack_ptr] = node.right
            if node.left != -1:
                stack_ptr += 1
                stack[stack_ptr] = node.left
    
    return min_dist, target_id

@ti.func
def point_in_aabb(self, p, box_min, box_max):
    """Fast AABB containment test with margin"""
    margin = min_dist  # Current closest distance
    return (p.x >= box_min.x - margin and p.x <= box_max.x + margin and
            p.y >= box_min.y - margin and p.y <= box_max.y + margin and
            p.z >= box_min.z - margin and p.z <= box_max.z + margin)
```

**Expected Speedup:** 3-10x for scenes with 10+ objects

---

### 2. **Optimize SDF Cache Implementation**

**Current Issue:** Your SDF cache isn't actually being filled. The `bake_sdf_grid` method creates the grid but doesn't populate it.

**Implementation:**

```python
@ti.kernel
def bake_sdf_grid(self):
    """Actually populate the SDF cache grid"""
    print("[Renderer] Baking SDF Grid...")
    
    for I in ti.grouped(self.sdf_cache_grid):
        # Convert grid indices to world space
        uvw = ti.cast(I, ti.f32) / ti.cast(self.sdf_cache_res - 1, ti.f32)
        p = self.grid_bounds_min + uvw * (self.grid_bounds_max - self.grid_bounds_min)
        
        # Compute SDF at this point (without references for static cache)
        d, _ = self.scene_sdf_with_id(p, 0)
        
        # Apply slicing if needed for current slice state
        d = self.apply_slicing(d, p)
        
        self.sdf_cache_grid[I] = d
    
    print("[Renderer] SDF Grid Baked!")

@ti.func
def sample_sdf_grid(self, p):
    """Trilinear interpolation from cache"""
    # Map to grid coordinates
    uvw = (p - self.grid_bounds_min) / (self.grid_bounds_max - self.grid_bounds_min)
    
    # Out of bounds check
    if not ((uvw >= 0.0).all() and (uvw <= 1.0).all()):
        return 1e10  # Far outside
    
    # Grid position
    grid_pos = uvw * ti.cast(self.sdf_cache_res - 1, ti.f32)
    base = ti.floor(grid_pos)
    frac = grid_pos - base
    base_i = ti.cast(base, ti.i32)
    
    # Clamp to valid range
    base_i = ti.math.clamp(base_i, 0, self.sdf_cache_res - 2)
    
    # Fetch 8 corners
    c000 = self.sdf_cache_grid[base_i]
    c100 = self.sdf_cache_grid[base_i + ti.Vector([1, 0, 0])]
    c010 = self.sdf_cache_grid[base_i + ti.Vector([0, 1, 0])]
    c110 = self.sdf_cache_grid[base_i + ti.Vector([1, 1, 0])]
    c001 = self.sdf_cache_grid[base_i + ti.Vector([0, 0, 1])]
    c101 = self.sdf_cache_grid[base_i + ti.Vector([1, 0, 1])]
    c011 = self.sdf_cache_grid[base_i + ti.Vector([0, 1, 1])]
    c111 = self.sdf_cache_grid[base_i + ti.Vector([1, 1, 1])]
    
    # Trilinear interpolation
    c00 = ti.math.mix(c000, c100, frac.x)
    c10 = ti.math.mix(c010, c110, frac.x)
    c01 = ti.math.mix(c001, c101, frac.x)
    c11 = ti.math.mix(c011, c111, frac.x)
    
    c0 = ti.math.mix(c00, c10, frac.y)
    c1 = ti.math.mix(c01, c11, frac.y)
    
    return ti.math.mix(c0, c1, frac.z)
```

**Cache Invalidation Strategy:**

```python
def __init__(self, ...):
    # ...
    self.sdf_cache_dirty = ti.field(dtype=ti.i32, shape=())
    self.sdf_cache_dirty[None] = 1  # Start dirty

def update_scene(self):
    """Call this when objects move or CSG changes"""
    self.sdf_cache_dirty[None] = 1

def render(self):
    # ...
    if self.use_sdf_cache[None] and self.sdf_cache_dirty[None]:
        self.bake_sdf_grid()
        self.sdf_cache_dirty[None] = 0
    # ...
```

**Expected Speedup:** 2-5x when cache is valid

---

### 3. **Sphere Tracing Step Size Optimization**

**Current Issue:** Fixed step size throughout entire march.

**Adaptive Step Sizing:**

```python
@ti.kernel
def render_visibility(self, ...):
    for i, j in self.vis_id:
        # ... ray setup ...
        
        d_total = ti.max(0.0, t_enter)
        hit_id = -1
        last_d = 1e10
        
        # Adaptive quality based on distance
        omega = 1.2  # Over-relaxation factor
        
        for step in range(max_steps):
            p = ro + rd * d_total
            d = 0.0
            
            if self.use_sdf_cache[None]:
                d = self.sample_sdf_grid(p)
            else:
                d, obj_id = self.scene_sdf_with_id(p, show_refs)
            
            d = self.apply_slicing(d, p)
            
            # Hit detection with cone tracing
            pixel_cone_radius = d_total * 0.001  # Grows with distance
            if d < pixel_cone_radius:
                if self.use_sdf_cache[None]:
                    _, hit_id = self.scene_sdf_with_id(p, show_refs)
                else:
                    hit_id = obj_id
                break
            
            # Over-relaxation when far from surface
            step_size = d
            if d > 1.0:  # Far from surface
                step_size = d * omega
                step_size = ti.min(step_size, last_d * 1.5)  # Prevent overshooting
            
            d_total += step_size
            last_d = d
            
            if d_total > t_exit or d_total > 5000.0:
                break
```

**Expected Speedup:** 20-30% fewer ray march steps

---

## High-Impact Optimizations

### 4. **Field System Integration Optimization**

**Current Issue:** Field sampling happens for every primitive evaluation, even when field influence is disabled.

```python
@ti.func
def evaluate_primitive(self, type_id, p, center, orientation, params):
    # ...
    field_val = 0.0
    if ti.static(self.has_field):  # ✓ Good - compile-time check
        if self.enable_field_influence[None]:  # ✗ BAD - runtime check every eval
            field_val = self.field_obj.sample(p)
    # ...
```

**Optimized:**

```python
# Option 1: Compile-time specialization (BEST)
def precompile(self):
    # ...
    if self.has_field and self.enable_field_influence[None]:
        self._compile_render_with_field()
    else:
        self._compile_render_without_field()

# Option 2: Hoist field sampling out of primitive loop
@ti.func
def scene_sdf_with_id_optimized(self, p, show_refs: ti.i32):
    # Sample field ONCE per point
    field_val = 0.0
    if ti.static(self.has_field):
        if self.enable_field_influence[None]:
            field_val = self.field_obj.sample(p)
    
    # Pass field_val into primitive evaluation
    for i in ti.static(range(len(self.objects))):
        d = self.evaluate_primitive_with_field(i, p, field_val)
        # ...
```

**Expected Speedup:** 10-15% when field is disabled

---

### 5. **Normal Calculation Optimization**

**Current Issue:** 4-point tetrahedron method requires 4 SDF evaluations.

**Optimize with forward differences when using SDF cache:**

```python
@ti.func
def get_normal_from_cache(self, p):
    """Fast normal from cached SDF gradient - O(1) lookups"""
    h = self.sdf_cache_grid_size  # Voxel size
    
    dx = self.sample_sdf_grid(p + ti.Vector([h, 0, 0])) - \
         self.sample_sdf_grid(p - ti.Vector([h, 0, 0]))
    dy = self.sample_sdf_grid(p + ti.Vector([0, h, 0])) - \
         self.sample_sdf_grid(p - ti.Vector([0, h, 0]))
    dz = self.sample_sdf_grid(p + ti.Vector([0, 0, h])) - \
         self.sample_sdf_grid(p - ti.Vector([0, 0, h]))
    
    return ti.Vector([dx, dy, dz]).normalized()

@ti.func
def get_normal_optimized(self, p, obj_idx: ti.i32):
    if self.use_sdf_cache[None]:
        return self.get_normal_from_cache(p)
    else:
        # Use existing tetrahedron method
        # ... current implementation
```

**Expected Speedup:** 2x faster normal computation

---

### 6. **Glass/Transparency Rendering Optimization**

**Current Issue:** Glass requires ray marching through interior (64-128 steps per pixel!)

**Optimization Strategies:**

```python
@ti.func
def render_glass_optimized(self, p, n, rd, mat, hit_id, ...):
    """Optimized glass with early termination and adaptive stepping"""
    
    # 1. Fast path for thin glass
    thickness = self.estimate_thickness(p, n, hit_id)
    if thickness < 0.1:
        return self.render_thin_glass(p, n, rd, mat)
    
    # 2. Use larger steps when marching through uniform material
    ior = mat.ior
    rd_in = self.refract(rd, n, 1.0 / ior)
    p_in = p - n * 0.01
    t_in = 0.0
    
    # Adaptive step count based on quality
    max_steps = 32 if self.quality[None] < 2 else 64
    
    for step_in in range(max_steps):
        p_curr = p_in + rd_in * t_in
        
        # Use larger steps far from surface
        d_in = -self.get_object_sdf(hit_id, p_curr)  # Negative inside
        
        if d_in < 0.01:  # Near exit surface
            break
        
        # Adaptive step size
        step_size = ti.max(d_in * 0.5, 0.05)
        t_in += step_size
        
        if t_in > 20.0:  # Safety limit
            break
    
    # ... rest of glass logic

@ti.func
def estimate_thickness(self, p, n, obj_id):
    """Quick thickness estimate by marching inward"""
    t = 0.0
    for i in range(8):  # Just 8 steps
        d = -self.get_object_sdf(obj_id, p - n * t)
        if d < 0.01:
            return t
        t += ti.max(d, 0.1)
        if t > 10.0:
            return 10.0
    return t
```

**Expected Speedup:** 2-3x for glass rendering

---

## Medium-Impact Optimizations

### 7. **Reduce Redundant Ray Direction Calculations**

**Current Issue:** Ray direction is recalculated identically in both passes.

```python
def render(self):
    # Pre-compute camera basis vectors ONCE
    cam_pos = self.camera.cam.curr_position
    cam_target = self.camera.cam.curr_lookat
    
    fwd = (cam_target - cam_pos).normalized()
    right = fwd.cross(ti.Vector([0, 1, 0])).normalized()
    up = right.cross(fwd)
    
    # Pass these to both kernels
    self.render_visibility(cam_pos, fwd, right, up, ...)
    self.render_shading(cam_pos, fwd, right, up, ...)

@ti.kernel
def render_visibility(self, cam_pos, fwd, right, up, ...):
    for i, j in self.vis_id:
        uv = ti.Vector([...])
        rd = (uv.x * right + uv.y * up + 1.5 * fwd).normalized()
        # ... rest of code
```

---

### 8. **Shadow Optimization**

**Current Issue:** Full ray march for every shadow ray.

```python
@ti.func
def calc_soft_shadow_optimized(self, ro, rd, t_min, t_max, k, show_refs):
    """Enhanced shadow with early termination"""
    res = 1.0
    t = t_min
    
    # Fewer steps for shadows (they're just binary)
    for i in range(24):  # Reduced from 32
        if t >= t_max or res < 0.01:  # Early exit if fully occluded
            break
            
        p = ro + rd * t
        d = 0.0
        
        # Use cache if available
        if self.use_sdf_cache[None]:
            d = self.sample_sdf_grid(p)
        else:
            d, _ = self.scene_sdf_with_id(p, show_refs)
        
        if d < 0.001:
            return 0.0  # Hard shadow
        
        # Penumbra calculation
        res = ti.min(res, k * d / t)
        
        # Adaptive step size
        t += ti.max(d, 0.1)  # Don't take tiny steps
    
    return ti.max(res, 0.0)
```

---

### 9. **Memory Layout Optimization**

**Current Issue:** Materials stored in struct-of-arrays could benefit from better packing.

```python
# In ObjectData struct - reorder for better alignment
ObjectData = ti.types.struct(
    # Hot data (accessed every iteration) - group together
    type_id=ti.i32,
    is_ref=ti.i32,
    csg_mode=ti.i32,
    center=ti.math.vec3,      # 12 bytes
    orientation=ti.math.vec4, # 16 bytes
    params=ti.math.vec4,      # 16 bytes
    
    # Cold data (accessed less frequently)
    aux_type_id=ti.i32,
    aux_center=ti.math.vec3,
    aux_orientation=ti.math.vec4,
    aux_params=ti.math.vec4,
    csg_k=ti.f32,
    
    # Material (only needed on hit)
    material=Material
)
```

---

### 10. **Lattice Evaluation Optimization**

**Current Issue:** Trigonometric functions called multiple times per evaluation.

```python
@ti.func
def evaluate_primitive(self, type_id, p, center, orientation, params):
    # ... 
    elif type_id == 3:  # Gyroid
        freq = 2.0 * ti.math.pi / params.x
        sp = p_local * freq
        
        # BEFORE: Multiple sin/cos calls
        # val = ti.sin(sp.x) * ti.cos(sp.y) + ...
        
        # AFTER: Store intermediate results
        sx, cx = ti.sin(sp.x), ti.cos(sp.x)
        sy, cy = ti.sin(sp.y), ti.cos(sp.y)
        sz, cz = ti.sin(sp.z), ti.cos(sp.z)
        
        val = sx * cy + sy * cz + sz * cx  # Re-use stored values
```

---

## Low-Hanging Fruit (Easy Wins)

### 11. **Compile-Time Constants**

```python
# Mark all resolution/size parameters as compile-time constants
@ti.kernel
def render_visibility(self, ...):
    res_x = ti.static(self.res[0])  # Compiler can optimize better
    res_y = ti.static(self.res[1])
    
    for i, j in self.vis_id:
        uv = ti.Vector([
            (i - 0.5 * res_x) / res_y,
            (j - 0.5 * res_y) / res_y
        ])
```

### 12. **Reduce Precision Where Appropriate**

```python
# Use f32 instead of f64 for fields that don't need extra precision
class Scene:
    def __init__(self, ...):
        # Visibility buffer only needs i16 for object IDs
        self.vis_id = ti.field(dtype=ti.i16, shape=res)  # Was i32
        
        # Depth can be f32
        self.vis_depth = ti.field(dtype=ti.f32, shape=res)
```

### 13. **Eliminate Redundant Calculations**

```python
@ti.func
def apply_slicing(self, d, p):
    for i in range(self.num_slices):
        state = self.slices[i].state
        if state != 0:
            plane = self.slices[i].data
            n = ti.Vector([plane.x, plane.y, plane.z])  # Extract once
            
            # BEFORE:
            # plane_d = p.dot(n) - plane.w
            
            # AFTER: Pre-compute in setup
            # Store plane as vec4 where w = -dist for dot product offset
            plane_d = p.dot(n) + plane.w  # One less subtraction per pixel
```

---

## Profiling Recommendations

### Add Performance Counters

```python
class Scene:
    def __init__(self, ...):
        # Performance tracking
        self.perf_ray_steps = ti.field(dtype=ti.i32, shape=())
        self.perf_sdf_calls = ti.field(dtype=ti.i32, shape=())
        self.perf_cache_hits = ti.field(dtype=ti.i32, shape=())

@ti.kernel
def render_visibility(self, ...):
    # Reset counters
    self.perf_ray_steps[None] = 0
    
    for i, j in self.vis_id:
        # ...
        for step in range(max_steps):
            ti.atomic_add(self.perf_ray_steps[None], 1)
            # ...

def show_performance_stats(self):
    """Display after render"""
    total_pixels = self.res[0] * self.res[1]
    avg_steps = self.perf_ray_steps[None] / total_pixels
    print(f"Avg ray steps per pixel: {avg_steps:.1f}")
```

---

## Implementation Priority

### Phase 1 - Critical (Do First)
1. **Fix BVH traversal** - Biggest potential speedup
2. **Populate SDF cache** - Currently not working at all
3. **Adaptive sphere tracing** - Reduces steps by 20-30%

### Phase 2 - High Impact
4. **Field system optimization** - Reduce redundant sampling
5. **Normal calculation optimization** - 2x faster when using cache
6. **Glass rendering optimization** - Major bottleneck for transparent objects

### Phase 3 - Polish
7-13. **All remaining optimizations** - Cumulative 30-50% improvement

---

## Expected Overall Performance Improvement

- **Without SDF cache**: 3-5x faster (mainly from BVH)
- **With SDF cache**: 5-10x faster (BVH + cache + optimizations)
- **Static scenes**: Up to 15x faster (fully cached)

---

## Testing Checklist

After implementing optimizations, test:

- [ ] Single primitive rendering (baseline)
- [ ] 10 objects (BVH benefit starts)
- [ ] 50+ objects (BVH critical)
- [ ] Complex lattices (Gyroid, SchwarzP)
- [ ] Glass/transparent materials
- [ ] Camera movement (cache invalidation)
- [ ] Slicing planes active
- [ ] Field influence enabled/disabled

---

## Additional Notes

### Taichi-Specific Optimizations

1. **Use `ti.loop_config(block_dim=256)`** for memory-bound kernels
2. **Prefer `ti.static` for compile-time constants**
3. **Use `@ti.func` for inlining hot functions**
4. **Keep local variables in registers** - avoid field writes in inner loops

### Debugging Tips

```python
# Add debug visualization
@ti.kernel
def debug_render_heatmap(self):
    """Visualize ray march step count"""
    for i, j in self.pixels:
        step_count = self.debug_steps[i, j]
        # Map to color: blue (few steps) to red (many steps)
        t = ti.math.clamp(step_count / 128.0, 0.0, 1.0)
        self.pixels[i, j] = ti.Vector([t, 0, 1.0 - t])
```

---

## Conclusion

Your renderer has a solid foundation with deferred rendering and spatial hashing. The biggest opportunities are:

1. **Fixing BVH traversal** (not currently used)
2. **Populating SDF cache** (not currently working)  
3. **Adaptive sphere tracing** (easy win)

These three changes alone should give you 3-5x performance improvement. The remaining optimizations are polish that can add another 50-100% on top.

Good luck with the optimizations! Feel free to ask questions about any specific section.
