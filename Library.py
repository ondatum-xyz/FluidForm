import taichi as ti
from GeometryObject import Material

@ti.data_oriented
class MaterialsLibrary:
    def __init__(self):
        pass

    @property
    def red_glass(self):
        return Material(
            color=ti.Vector([0.8, 0.05, 0.05]), # Deep red
            alpha=0.2,                        # Transparent
            metallic=0.0,                     # Dielectric
            roughness=0.05,                   # Very smooth
            ior=1.5                           # Glass IOR
        )

    @property
    def cyan_glass(self):
        return Material(
            color=ti.Vector([0.1, 0.9, 0.95]), # Cyan/Water
            alpha=0.2,                        # Very Transparent
            metallic=0.0,
            roughness=0.02,                   # Ultra smooth
            ior=1.33                          # Water IOR
        )

    @property
    def green_glass(self):
        return Material(
            color=ti.Vector([0.1, 0.8, 0.2]),
            alpha=0.2,
            metallic=0.0,
            roughness=0.05,
            ior=1.5
        )

    @property
    def blue_glass(self):
        return Material(
            color=ti.Vector([0.1, 0.2, 0.9]),
            alpha=0.2,
            metallic=0.0,
            roughness=0.05,
            ior=1.5
        )
    
    @property
    def yellow_glass(self):
        return Material(
            color=ti.Vector([0.9, 0.9, 0.1]),
            alpha=0.3,
            metallic=0.0,
            roughness=0.05,
            ior=1.5
        )

    @property
    def purple_glass(self):
        return Material(
            color=ti.Vector([0.6, 0.1, 0.8]),
            alpha=0.3,
            metallic=0.0,
            roughness=0.05,
            ior=1.5
        )

    @property
    def orange_glass(self):
        return Material(
            color=ti.Vector([0.9, 0.5, 0.1]),
            alpha=0.3,
            metallic=0.0,
            roughness=0.05,
            ior=1.5
        )
        
    @property
    def clear_glass(self):
        return Material(
            color=ti.Vector([0.95, 0.95, 0.95]),
            alpha=0.1,
            metallic=0.0,
            roughness=0.02,
            ior=1.5
        )

    @property
    def matte_white(self):
        return Material(
            color=ti.Vector([0.9, 0.9, 0.9]),
            alpha=1.0,
            metallic=0.0,
            roughness=0.9,
            ior=1.45
        )
        
    @property
    def default_grey(self):
        return Material(
            color=ti.Vector([0.7, 0.7, 0.7]),
            alpha=1.0,
            metallic=0.0,
            roughness=0.5,
            ior=1.45)