"""Public API surface for downstream consumers.

FluidForm's own modules (``SceneRenderer``, ``GeometryObject``,
``Primitives``, ``MeshObject``, ...) are organized by implementation
concern, not by what an external project embedding FluidForm as a library
actually needs to import -- a downstream consumer reaching into
``fluidform.SceneRenderer`` for ``Scene`` couples it to that internal
module layout, which is free to change independently of this surface.

Import from here instead of FluidForm's internal modules when building a
scene, defining custom primitives, or loading meshes from another project.
Re-exports only; no new behavior lives in this module.

    from fluidform.api import Scene, Camera, BuildVolume, GeometryObject

If something you need isn't re-exported here yet, add it rather than
reaching into the internal module directly -- keeps this the single place
that enumerates FluidForm's supported downstream surface.
"""
from .Assets.Library import MaterialsLibrary
from .GeometryObject import GeometryObject, Material
from .MeshObject import MeshObject
from .Primitives import Capsule, Cone, Cylinder, Primitives, Sphere, Torus
from .SceneRenderer import BuildVolume, Camera, Scene

__all__ = [
    "BuildVolume",
    "Camera",
    "Capsule",
    "Cone",
    "Cylinder",
    "GeometryObject",
    "Material",
    "MaterialsLibrary",
    "MeshObject",
    "Primitives",
    "Scene",
    "Sphere",
    "Torus",
]
