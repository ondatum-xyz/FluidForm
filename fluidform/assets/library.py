from ..geometry_object import Material

class MaterialsLibrary:
    """Ready-made materials, one property each: ``MaterialsLibrary().gold``.

    Each property returns a new `Material`, so changing one doesn't change
    the preset.
    """
    def __init__(self):
        pass

    @property
    def red_glass(self):
        return Material(
            color=(0.8, 0.05, 0.05), # Deep red
            alpha=0.3,                        # Transparent
            metallic=0.0,                     # Dielectric
            roughness=0.00,                   # Very smooth
            ior=1.5                           # Glass IOR
        )

    @property
    def cyan_glass(self):
        return Material(
            color=(0.1, 0.9, 0.95), # Cyan/Water
            alpha=0.3,                        # Very Transparent
            metallic=0.0,
            roughness=0.02,                   # Ultra smooth
            ior=1.33                          # Water IOR
        )

    @property
    def green_glass(self):
        return Material(
            color=(0.1, 0.8, 0.2),
            alpha=0.3,
            metallic=0.0,
            roughness=0.00,
            ior=1.5
        )

    @property
    def blue_glass(self):
        return Material(
            color=(0.1, 0.2, 0.9),
            alpha=0.3,
            metallic=0.0,
            roughness=0.05,
            ior=1.5
        )
    
    @property
    def yellow_glass(self):
        return Material(
            color=(0.9, 0.9, 0.1),
            alpha=0.4,
            metallic=0.0,
            roughness=0.00,
            ior=1.5
        )

    @property
    def purple_glass(self):
        return Material(
            color=(0.6, 0.1, 0.8),
            alpha=0.3,
            metallic=0.0,
            roughness=0.00,
            ior=1.5
        )

    @property
    def orange_glass(self):
        return Material(
            color=(0.9, 0.5, 0.1),
            alpha=0.3,
            metallic=0.0,
            roughness=0.00,
            ior=1.5
        )
        
    @property
    def clear_glass(self):
        return Material(
            color=(0.95, 0.95, 0.95),
            alpha=0.1,
            metallic=0.0,
            roughness=0.00,
            ior=1.5
        )

    @property
    def matte_white(self):
        return Material(
            color=(0.9, 0.9, 0.9),
            alpha=1.0,
            metallic=0.0,
            roughness=1.0,
            ior=1.45
        )
        
    @property
    def default_grey(self):
        return Material(
            color=(0.7, 0.7, 0.7),
            alpha=1.0,
            metallic=0.0,
            roughness=0.0,
            ior=1.45)

    @property
    def copper(self):
        # Patinated, aged copper — desaturated from the rosy chrome preset and
        # noticeably rough so it reads as "dull metal" rather than mirror.
        return Material(
            color=(0.78, 0.50, 0.36),
            alpha=1.0,
            metallic=1.0,
            roughness=0.55,
            ior=1.45
        )

    @property
    def stainless_steel(self):
        return Material(
            color=(0.75, 0.75, 0.75),
            alpha=1.0,
            metallic=1.0,
            roughness=0.22,
            ior=1.45
        )

    @property
    def platinum(self):
        return Material(
            color=(0.85, 0.85, 0.88),
            alpha=1.0,
            metallic=1.0,
            roughness=0.12,
            ior=1.45
        )

    @property
    def black_anodized(self):
        return Material(
            color=(0.05, 0.05, 0.05),
            alpha=1.0,
            metallic=0.9,
            roughness=0.35,
            ior=1.45
        )

    @property
    def gold(self):
        return Material(
            color=(1.0, 0.78, 0.34),
            alpha=1.0,
            metallic=1.0,
            roughness=0.22,
            ior=1.45
        )

    @property
    def aluminum(self):
        return Material(
            color=(0.8, 0.82, 0.85),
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
            color=(0.28, 0.285, 0.29),
            alpha=1.0,
            metallic=1.0,
            roughness=0.75,
            ior=1.45
        )

    @property
    def bronze(self):
        # Aged bronze — noticeably matte.
        return Material(
            color=(0.72, 0.48, 0.22),
            alpha=1.0,
            metallic=1.0,
            roughness=0.50,
            ior=1.45
        )

    @property
    def vapor(self):
        return Material(
            color=(0.9, 0.95, 1.0), # Pale blue-white
            alpha=0.05,                        # Very transparent base
            metallic=0.0,
            roughness=0.5,
            ior=1.01                           # Close to air
        )
    # ── The studio palette (the showcase renders and the manual's figures) ──────
    # Engineering finishes as they photograph under the procedural studio
    # (fluidform.studio): metals a shade under their catalogue albedo, so they
    # keep their colour against the softboxes, and media that tint by thickness
    # (attenuation_distance, in mm) instead of a flat stain.

    @property
    def anodised_aluminium(self):
        """Clear-anodised aluminium: a cool, satin silver."""
        return Material(color=(0.78, 0.80, 0.83), alpha=1.0, metallic=1.0, roughness=0.34, ior=1.45)

    @property
    def anodised_graphite(self):
        """Grey (graphite) anodised aluminium: a dark satin metal for housings and frames."""
        return Material(color=(0.22, 0.23, 0.25), alpha=1.0, metallic=1.0, roughness=0.32, ior=1.45)

    @property
    def blasted_titanium(self):
        """Bead-blasted Ti-6Al-4V: warm grey, matte."""
        return Material(color=(0.56, 0.54, 0.51), alpha=1.0, metallic=1.0, roughness=0.52, ior=1.45)

    @property
    def pa12_white(self):
        """Sintered PA12 (nylon), natural white: a soft, chalky polymer."""
        return Material(color=(0.86, 0.85, 0.82), alpha=1.0, metallic=0.0, roughness=0.75, ior=1.5)

    @property
    def brass(self):
        """Machined brass."""
        return Material(color=(0.88, 0.70, 0.40), alpha=1.0, metallic=1.0, roughness=0.24, ior=1.45)

    @property
    def satin_copper(self):
        """Bright copper with a satin finish (``copper`` is the aged, rough one)."""
        return Material(color=(0.92, 0.58, 0.42), alpha=1.0, metallic=1.0, roughness=0.30, ior=1.45)

    @property
    def tinted_resin(self):
        """Amber SLA resin: clear in thin walls, honey where it is thick."""
        return Material(color=(0.95, 0.66, 0.30), alpha=0.2, metallic=0.0, roughness=0.04, ior=1.52,
                        attenuation_distance=25.0, scatter=0.01)

    @property
    def studio_glass(self):
        """Clear glass with a faint green-grey body, so its edges read."""
        return Material(color=(0.86, 0.93, 0.92), alpha=0.1, metallic=0.0, roughness=0.0, ior=1.5,
                        attenuation_distance=60.0)

    @property
    def smoked_glass(self):
        """Smoked (grey) glass: shows the shape of what is inside without competing with it."""
        return Material(color=(0.40, 0.42, 0.45), alpha=0.12, metallic=0.0, roughness=0.02, ior=1.5,
                        attenuation_distance=30.0)

    @property
    def hot_fluid(self):
        """The hot stream: amber, deepening with depth."""
        return Material(color=(1.0, 0.52, 0.10), alpha=0.3, metallic=0.0, roughness=0.02, ior=1.33,
                        attenuation_distance=6.0)

    @property
    def cold_fluid(self):
        """The cold stream: teal, deepening with depth."""
        return Material(color=(0.08, 0.66, 0.72), alpha=0.3, metallic=0.0, roughness=0.02, ior=1.33,
                        attenuation_distance=6.0)
