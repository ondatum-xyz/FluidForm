import taichi as ti
from ..geometry_object import Material

@ti.data_oriented
class MaterialsLibrary:
    def __init__(self):
        pass

    @property
    def red_glass(self):
        return Material(
            color=ti.Vector([0.8, 0.05, 0.05]), # Deep red
            alpha=0.3,                        # Transparent
            metallic=0.0,                     # Dielectric
            roughness=0.00,                   # Very smooth
            ior=1.5                           # Glass IOR
        )

    @property
    def cyan_glass(self):
        return Material(
            color=ti.Vector([0.1, 0.9, 0.95]), # Cyan/Water
            alpha=0.3,                        # Very Transparent
            metallic=0.0,
            roughness=0.02,                   # Ultra smooth
            ior=1.33                          # Water IOR
        )

    @property
    def green_glass(self):
        return Material(
            color=ti.Vector([0.1, 0.8, 0.2]),
            alpha=0.3,
            metallic=0.0,
            roughness=0.00,
            ior=1.5
        )

    @property
    def blue_glass(self):
        return Material(
            color=ti.Vector([0.1, 0.2, 0.9]),
            alpha=0.3,
            metallic=0.0,
            roughness=0.05,
            ior=1.5
        )
    
    @property
    def yellow_glass(self):
        return Material(
            color=ti.Vector([0.9, 0.9, 0.1]),
            alpha=0.4,
            metallic=0.0,
            roughness=0.00,
            ior=1.5
        )

    @property
    def purple_glass(self):
        return Material(
            color=ti.Vector([0.6, 0.1, 0.8]),
            alpha=0.3,
            metallic=0.0,
            roughness=0.00,
            ior=1.5
        )

    @property
    def orange_glass(self):
        return Material(
            color=ti.Vector([0.9, 0.5, 0.1]),
            alpha=0.3,
            metallic=0.0,
            roughness=0.00,
            ior=1.5
        )
        
    @property
    def clear_glass(self):
        return Material(
            color=ti.Vector([0.95, 0.95, 0.95]),
            alpha=0.1,
            metallic=0.0,
            roughness=0.00,
            ior=1.5
        )

    @property
    def matte_white(self):
        return Material(
            color=ti.Vector([0.9, 0.9, 0.9]),
            alpha=1.0,
            metallic=0.0,
            roughness=1.0,
            ior=1.45
        )
        
    @property
    def default_grey(self):
        return Material(
            color=ti.Vector([0.7, 0.7, 0.7]),
            alpha=1.0,
            metallic=0.0,
            roughness=0.0,
            ior=1.45)

    @property
    def copper(self):
        # Patinated, aged copper — desaturated from the rosy chrome preset and
        # noticeably rough so it reads as "dull metal" rather than mirror.
        return Material(
            color=ti.Vector([0.78, 0.50, 0.36]),
            alpha=1.0,
            metallic=1.0,
            roughness=0.55,
            ior=1.45
        )

    @property
    def stainless_steel(self):
        return Material(
            color=ti.Vector([0.75, 0.75, 0.75]),
            alpha=1.0,
            metallic=1.0,
            roughness=0.22,
            ior=1.45
        )

    @property
    def platinum(self):
        return Material(
            color=ti.Vector([0.85, 0.85, 0.88]),
            alpha=1.0,
            metallic=1.0,
            roughness=0.12,
            ior=1.45
        )

    @property
    def black_anodized(self):
        return Material(
            color=ti.Vector([0.05, 0.05, 0.05]),
            alpha=1.0,
            metallic=0.9,
            roughness=0.35,
            ior=1.45
        )

    @property
    def gold(self):
        return Material(
            color=ti.Vector([1.0, 0.78, 0.34]),
            alpha=1.0,
            metallic=1.0,
            roughness=0.22,
            ior=1.45
        )

    @property
    def aluminum(self):
        return Material(
            color=ti.Vector([0.8, 0.82, 0.85]),
            alpha=1.0,
            metallic=1.0,
            roughness=0.28,
            ior=1.45
        )

    @property
    def printed_aluminum(self):
        # As-printed LPBF AlSi10Mg: darker and far rougher than polished
        # `aluminum` (Ra ~6-12 um reads as a broad microfacet lobe).
        return Material(
            color=ti.Vector([0.28, 0.285, 0.29]),
            alpha=1.0,
            metallic=1.0,
            roughness=0.75,
            ior=1.45
        )

    @property
    def bronze(self):
        # Aged bronze — noticeably matte.
        return Material(
            color=ti.Vector([0.72, 0.48, 0.22]),
            alpha=1.0,
            metallic=1.0,
            roughness=0.50,
            ior=1.45
        )

    @property
    def vapor(self):
        return Material(
            color=ti.Vector([0.9, 0.95, 1.0]), # Pale blue-white
            alpha=0.05,                        # Very transparent base
            metallic=0.0,
            roughness=0.5,
            ior=1.01                           # Close to air
        )