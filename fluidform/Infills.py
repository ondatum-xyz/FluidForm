import taichi as ti
from .GeometryObject import GeometryObject

@ti.data_oriented
class Lattice(GeometryObject):
    def __init__(self, lattice_type='skeletal', **kwargs):
        super().__init__(**kwargs)
        # lattice_type: 'skeletal' (thickened surface/struts) or 'sheet' (solid volume bounded by surface)
        self.lattice_type = 1 if lattice_type == 'sheet' else 0 
        self.coord_type = 0 # 0: Cartesian, 1: Cylindrical, 2: Polar

    def set_cartesian(self):
        self.coord_type = 0
        return self

    def set_cylindrical(self):
        self.coord_type = 1
        return self

    def set_polar(self):
        self.coord_type = 2
        return self
        
    def set_field_driven(self):
        self.lattice_type += 10.0
        return self

    def set_field_type_driven(self):
        self.lattice_type += 20.0
        return self

    @ti.func
    def apply_coords(self, p: ti.math.vec3) -> ti.math.vec3:
        res = p
        if self.coord_type == 1:
            r = ti.Vector([p.x, p.z]).norm()
            theta = ti.atan2(p.z, p.x)
            res = ti.Vector([r, theta, p.y])
        elif self.coord_type == 2:
            r = p.norm()
            theta = ti.atan2(p.z, p.x)
            phi = ti.acos(p.y / (r + 1e-6))
            res = ti.Vector([r, theta, phi])
        return res

# Alias for backward compatibility
Infills = Lattice

@ti.data_oriented
class Gyroid(Lattice):
    def __init__(self, period, thickness, center=ti.Vector([0.0, 0.0, 0.0]), orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]), lattice_type='skeletal', **kwargs):
        super().__init__(lattice_type=lattice_type, **kwargs)
        self.period = period
        self.thickness = thickness
        self.center = center
        self.orientation = orientation

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        p_rel = p - self.center
        p_local = self.rotate_vector(p_rel, self.quat_inv(self.orientation))
        p_mapped = self.apply_coords(p_local)
        
        freq = 2.0 * ti.math.pi / self.period
        sp = p_mapped * freq
        val = ti.sin(sp.x) * ti.cos(sp.y) + ti.sin(sp.y) * ti.cos(sp.z) + ti.sin(sp.z) * ti.cos(sp.x)
        
        d = val
        if self.lattice_type == 0: # Skeletal
            d = ti.abs(val) - self.thickness
        else: # Sheet
            d = val - self.thickness
            
        return 0.5 * d / freq

@ti.data_oriented
class SchwarzP(Lattice):
    def __init__(self, period, thickness, center=ti.Vector([0.0, 0.0, 0.0]), orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]), lattice_type='skeletal', **kwargs):
        super().__init__(lattice_type=lattice_type, **kwargs)
        self.period = period
        self.thickness = thickness
        self.center = center
        self.orientation = orientation

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        p_rel = p - self.center
        p_local = self.rotate_vector(p_rel, self.quat_inv(self.orientation))
        p_mapped = self.apply_coords(p_local)
        
        freq = 2.0 * ti.math.pi / self.period
        sp = p_mapped * freq
        val = ti.cos(sp.x) + ti.cos(sp.y) + ti.cos(sp.z)
        
        d = val
        if self.lattice_type == 0: # Skeletal
            d = ti.abs(val) - self.thickness
        else: # Sheet
            d = val - self.thickness # P-surface divides space
            
        return 0.5 * d / freq

@ti.data_oriented
class SchwarzD(Lattice):
    def __init__(self, period, thickness, center=ti.Vector([0.0, 0.0, 0.0]), orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]), lattice_type='skeletal', **kwargs):
        super().__init__(lattice_type=lattice_type, **kwargs)
        self.period = period
        self.thickness = thickness
        self.center = center
        self.orientation = orientation

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        p_rel = p - self.center
        p_local = self.rotate_vector(p_rel, self.quat_inv(self.orientation))
        p_mapped = self.apply_coords(p_local)
        
        freq = 2.0 * ti.math.pi / self.period
        sp = p_mapped * freq
        val = ti.sin(sp.x) * ti.sin(sp.y) * ti.sin(sp.z) + \
              ti.sin(sp.x) * ti.cos(sp.y) * ti.cos(sp.z) + \
              ti.cos(sp.x) * ti.sin(sp.y) * ti.cos(sp.z) + \
              ti.cos(sp.x) * ti.cos(sp.y) * ti.sin(sp.z)
              
        d = val
        if self.lattice_type == 0: # Skeletal
            d = ti.abs(val) - self.thickness
        else: # Sheet
            d = val - self.thickness
            
        return 0.5 * d / freq

@ti.data_oriented
class GridLattice(Lattice):
    """
    A strut-based lattice composed of an infinite grid of connected rods.
    """
    def __init__(self, period, thickness, center=ti.Vector([0.0, 0.0, 0.0]), orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]), grid_type='orthogonal', **kwargs):
        super().__init__(lattice_type='skeletal', **kwargs)
        self.period = period
        self.thickness = thickness
        self.center = center
        self.orientation = orientation
        
        self.grid_type_id = 0
        if grid_type == 'diagonal': self.grid_type_id = 1
        elif grid_type == 'reinforced': self.grid_type_id = 2

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        p_rel = p - self.center
        p_local = self.rotate_vector(p_rel, self.quat_inv(self.orientation))
        p_mapped = self.apply_coords(p_local)
        
        # Domain repetition
        q = (ti.math.fract(p_mapped / self.period + 0.5) - 0.5) * self.period
        qa = ti.abs(q)
        
        dist = 1e10
        
        # Distance to axes (struts)
        if ti.static(self.grid_type_id == 0 or self.grid_type_id == 2):
            d_ortho = ti.min(ti.Vector([qa.y, qa.z]).norm(), ti.min(ti.Vector([qa.x, qa.z]).norm(), ti.Vector([qa.x, qa.y]).norm()))
            dist = ti.min(dist, d_ortho)
        
        # Diagonal struts (Center to Corners)
        if ti.static(self.grid_type_id == 1 or self.grid_type_id == 2):
            # Segment from (0,0,0) to (0.5, 0.5, 0.5) * period in folded space
            corner = ti.Vector([0.5, 0.5, 0.5]) * self.period
            h = ti.math.clamp(qa.dot(corner) / corner.dot(corner), 0.0, 1.0)
            d_diag = (qa - corner * h).norm()
            dist = ti.min(dist, d_diag)
            
        return dist - self.thickness

@ti.data_oriented
class Lidinoid(Lattice):
    def __init__(self, period, thickness, center=ti.Vector([0.0, 0.0, 0.0]), orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]), lattice_type='skeletal', **kwargs):
        super().__init__(lattice_type=lattice_type, **kwargs)
        self.period = period
        self.thickness = thickness
        self.center = center
        self.orientation = orientation

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        p_rel = p - self.center
        p_local = self.rotate_vector(p_rel, self.quat_inv(self.orientation))
        p_mapped = self.apply_coords(p_local)
        
        freq = 2.0 * ti.math.pi / self.period
        sp = p_mapped * freq
        
        sx, sy, sz = ti.sin(sp.x), ti.sin(sp.y), ti.sin(sp.z)
        cx, cy, cz = ti.cos(sp.x), ti.cos(sp.y), ti.cos(sp.z)
        c2x, c2y, c2z = ti.cos(2.0*sp.x), ti.cos(2.0*sp.y), ti.cos(2.0*sp.z)
        
        val = 0.5 * (sx*cy*cz + cx*sy*cz + cx*cy*sz) - 0.5 * (c2x*c2y + c2y*c2z + c2z*c2x)
        
        d = val
        if self.lattice_type == 0: d = ti.abs(val) - self.thickness
        else: d = val - self.thickness
            
        return 0.5 * d / freq

@ti.data_oriented
class Neovius(Lattice):
    def __init__(self, period, thickness, center=ti.Vector([0.0, 0.0, 0.0]), orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]), lattice_type='skeletal', **kwargs):
        super().__init__(lattice_type=lattice_type, **kwargs)
        self.period = period
        self.thickness = thickness
        self.center = center
        self.orientation = orientation

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        p_rel = p - self.center
        p_local = self.rotate_vector(p_rel, self.quat_inv(self.orientation))
        p_mapped = self.apply_coords(p_local)
        
        freq = 2.0 * ti.math.pi / self.period
        sp = p_mapped * freq
        
        cx, cy, cz = ti.cos(sp.x), ti.cos(sp.y), ti.cos(sp.z)
        val = 3.0 * (cx + cy + cz) + 4.0 * cx * cy * cz
        
        d = val
        if self.lattice_type == 0: d = ti.abs(val) - self.thickness
        else: d = val - self.thickness
            
        return 0.25 * d / freq