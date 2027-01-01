"""FluidForm: GPU-accelerated implicit geometry (SDFs) for 3D printing and visualisation.

The public API is importable straight from the package::

    from fluidform import Scene, Box, Gyroid, MaterialsLibrary

Names are resolved lazily, so ``import fluidform`` imports only what you use.
Vectors (``center``, ``bounds``, colours, ...) are stored as :class:`Vec`, a small
NumPy array; pass a tuple, list or array (``vec3(x, y, z)`` makes one).
"""
import importlib
import importlib.abc
import importlib.util
import logging
import sys
import warnings

__version__ = "0.6.0"

logging.getLogger("fluidform").addHandler(logging.NullHandler())

# Public name -> submodule that defines it.
_EXPORTS = {
    # Scene
    "Scene": "scene_renderer", "Camera": "scene_renderer", "BuildVolume": "scene_renderer",
    "LineSet": "overlays", "FieldSlice": "overlays", "FieldVolume": "overlays",
    # Base classes and materials
    "GeometryObject": "geometry_object", "Material": "geometry_object",
    "CustomSDF": "custom_sdf",
    "Vec": "vec", "vec3": "vec", "vec4": "vec",
    "MaterialsLibrary": "assets.library",
    # Primitives
    **{n: "primitives" for n in (
        "Primitives", "Box", "Sphere", "Torus", "Cylinder", "Pipe", "Cone", "Capsule",
        "Helix", "Pyramid", "Polyhedron", "Spline", "Sweep", "LineSegments",
        "RevolutionSolid", "Thread", "RoundedBox", "Ellipsoid", "HexPrism", "Octahedron",
        "RoundedCylinder", "Link", "TriangularPrism", "CutSphere", "CutHollowSphere",
        "SolidAngle", "RoundCone", "DeathStar", "Vesica", "lookup_thread", "list_threads")},
    # Lattice infills
    **{n: "infills" for n in (
        "Lattice", "Gyroid", "SchwarzP", "SchwarzD", "GridLattice", "Lidinoid", "Neovius",
        "FischerKoch", "SplitP", "GyroidShell", "CircularGyroid", "SphericalGyroid",
        "BlendedGyroid")},
    # Meshes, fluids, fields
    "MeshObject": "mesh_object", "FluidSystem": "fluid_system", "PointCloud": "point_cloud",
    "PointCloudField": "field",
    # Medical imaging volumes
    **{n: "medical" for n in ("ImageVolume", "ScanObject", "read_dicom", "read_nifti", "write_nifti")},
    # Generative geometry
    "PipeNetworkBuilder": "pipe_network",
    "FractalManifold": "fractal_manifold", "FractalTreeSpec": "fractal_manifold",
    "PlanarFractal": "fractal_manifold",
    **{n: "evolving_section" for n in (
        "EvolvingSection", "SectionStrip", "SplittingSection", "MazeSection",
        "DiscSplittingSection", "TransitionSection", "ChainSection", "FingeringSection")},
    # Production finishes (render only)
    **{n: "finishes" for n in (
        "FDMFinish", "PowderBedFinish", "ResinFinish", "MachinedFinish", "ProductionFinish")},
    # Production limits: checks and optimising for a method
    **{n: "production" for n in (
        "ProductionReport", "ProductionOptimisation", "check_production", "optimise_for_production")},
    # Export and analysis
    "MarchingCubes": "marching_cubes", "SceneVoxeliser": "voxelizer", "SampledDomain": "sampled_domain",
    "PrintabilityAnalyser": "printability", "PrintabilityReport": "printability",
    "FeatureSizeChecker": "printability", "FeatureSizeReport": "printability",
    "analyse_lattice": "lattice_metrics", "LatticeReport": "lattice_metrics",
    "SizeStats": "lattice_metrics",
    # Runtime
    "enable_console_logging": "_runtime",
}

__all__ = sorted(_EXPORTS) + ["__version__"]

# Old public name -> (submodule, new name). They resolve with a DeprecationWarning
# until 1.0 and are not in __all__.
_RENAMED = {"SceneVoxelizer": ("voxelizer", "SceneVoxeliser")}


def __getattr__(name):
    if name in _RENAMED:
        module, new = _RENAMED[name]
        warnings.warn(f"fluidform.{name} is deprecated and will be removed in 1.0; use fluidform.{new}",
                      DeprecationWarning, stacklevel=2)
        return getattr(importlib.import_module(f".{module}", __name__), new)
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module 'fluidform' has no attribute {name!r}")
    value = getattr(importlib.import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_EXPORTS))


# --- Deprecated CamelCase module names (renamed in 0.2.0, removed in 1.0) ----
# A meta-path finder rather than shim files: on case-insensitive filesystems
# (macOS, Windows) ``Field.py`` and ``field.py`` can't both exist.
_LEGACY_MODULES = {
    "ControlsWindow": "controls_window", "EvolvingSection": "evolving_section",
    "Field": "field", "FluidSystem": "fluid_system", "FractalManifold": "fractal_manifold",
    "GeometryObject": "geometry_object", "Infills": "infills", "MarchingCubes": "marching_cubes",
    "MeshObject": "mesh_object", "PipeNetwork": "pipe_network", "PointCloud": "point_cloud",
    "PolyHexGrid": "poly_hex_grid", "Primitives": "primitives", "Printability": "printability",
    "References": "references", "SceneIO": "scene_io", "SceneRenderer": "scene_renderer",
    "StepWriter": "step_writer", "Voxelizer": "voxelizer",
    "Assets": "assets", "Assets.Library": "assets.library", "Assets.Themes": "assets.themes",
    "Physics": "physics",
}


class _AliasLoader(importlib.abc.Loader):
    def __init__(self, target):
        self.target = target

    def create_module(self, spec):
        module = importlib.import_module(self.target)
        self._real_spec = module.__spec__
        return module

    def exec_module(self, module):
        # The import system just stamped the alias spec onto the real module.
        module.__spec__ = self._real_spec


class _LegacyFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        prefix = __name__ + "."
        if not fullname.startswith(prefix):
            return None
        old = fullname[len(prefix):]
        new = _LEGACY_MODULES.get(old)
        if new is None:
            return None
        warnings.warn(
            f"'{fullname}' is deprecated and will be removed in 1.0; import from 'fluidform' or "
            f"'fluidform.{new}' instead", DeprecationWarning, stacklevel=2)
        return importlib.util.spec_from_loader(fullname, _AliasLoader(f"{prefix}{new}"))


sys.meta_path.insert(0, _LegacyFinder())
