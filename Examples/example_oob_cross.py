import sys
import os
import taichi as ti

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from GeometryObject import GeometryObject
from SceneRenderer import Scene, BuildVolume
from Library import MaterialsLibrary

# Initialize Materials
mat_lib = MaterialsLibrary()

@ti.data_oriented
class AnimatingCross(GeometryObject):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.time = ti.field(dtype=ti.f32, shape=())

    @ti.func
    def cylinder_sdf(self, p, center, orientation, radius, height):
        p_rel = p - center
        p_local = self.rotate_vector(p_rel, self.quat_inv(orientation))
        d_vec = ti.abs(ti.Vector([ti.Vector([p_local.x, p_local.z]).norm(), p_local.y])) - ti.Vector([radius, height * 0.5])
        return ti.min(ti.max(d_vec.x, d_vec.y), 0.0) + ti.Vector([ti.max(d_vec.x, 0.0), ti.max(d_vec.y, 0.0)]).norm()

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        t = self.time[None]
        
        center_y = 20.0 + 25.0 * ti.sin(t)
        center = ti.Vector([0.0, center_y, 0.0])
        
        radius = 2.0
        height = 20.0
        
        # Vertical Cylinder (Y-axis)
        d1 = self.cylinder_sdf(p, center, ti.Vector([0.0, 0.0, 0.0, 1.0]), radius, height)
        
        # Horizontal Cylinder (X-axis) - Rotate 90 deg around Z
        orientation2 = ti.Vector([0.0, 0.0, 0.7071, 0.7071])
        d2 = self.cylinder_sdf(p, center, orientation2, radius, height)
        
        # Horizontal Cylinder (Z-axis) - Rotate 90 deg around X
        orientation3 = ti.Vector([0.7071, 0.0, 0.0, 0.7071])
        d3 = self.cylinder_sdf(p, center, orientation3, radius, height)
        
        return self.smooth_union(d1, self.smooth_union(d2, d3))

def main():
    # Define Build Volume (Center at 0, 20, 0, Size 40x40x40)
    bv = BuildVolume(center=[0.0, 20.0, 0.0], size=[40.0, 40.0, 40.0], shape='box')
    
    cross = AnimatingCross()
    cross.material = mat_lib.cyan_glass
    
    renderer = Scene(
        name="OOB Cross Example", 
        res=(1280, 720), 
        build_volume=bv, 
        show_controls=True,
        theme="Dark",
        objects=[cross]
    )
    
    renderer.camera.cam.position(0, 40, 80)
    renderer.camera.cam.lookat(0, 20, 0)
    
    t = 0.0
    while renderer.window.running:
        renderer.camera.update(renderer.window, renderer.handle_input)
        
        t += 0.02
        cross.time[None] = t
        
        renderer.render(t)
        renderer.show()

if __name__ == "__main__":
    main()
