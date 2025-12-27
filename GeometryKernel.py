import taichi as ti
import math

ti.init(arch=ti.gpu)

@ti.data_oriented
class GeometryKernel:
    def __init__(self, period=1.0, thickness=0.1):
        self.period = period
        self.thickness = thickness

    ### Primitives
    @ti.func
    def box_sdf(self, p: ti.math.vec3, c: ti.math.vec3,  b: ti.math.vec3) -> ti.f32:
        # Compute the vector from box center to point p
        # p: point to evaluate
        # c: center of the box
        # r: rotational quaternion of the box (ignored here, axis-aligned box)
        # b: half-dimensions of the box

        q = ti.abs(p - c) - b
        # Calculate signed distance: exterior distance + interior distance
        # Exterior: L2 norm of positive components (distance to nearest edge/corner)
        # Interior: maximum negative component (penetration depth)
        return ti.Vector([ti.max(q.x, 0), ti.max(q.y, 0), ti.max(q.z, 0)]).norm() + \
               ti.min(ti.max(q.x, ti.max(q.y, q.z)), 0.0)
    
    ### Lattice Structures
    @ti.func
    def gyroid_sdf(self, p, c, period, thickness):
        # Shift point by center
        p_rel = p - c
        
        # Calculate frequency based on spatial period
        # freq = 2 * PI / period
        freq = 2 * ti.math.pi / period
        
        # Scale coordinates
        sp = p_rel * freq
        
        # Standard Gyroid trigonometric approximation
        val = ti.sin(sp.x) * ti.cos(sp.y) + \
            ti.sin(sp.y) * ti.cos(sp.z) + \
            ti.sin(sp.z) * ti.cos(sp.x)
        
        # Lipschitz correction: Dividing by freq maps the trigonometric
        # space back into world-space distance units.
        return (ti.abs(val) - thickness) / freq