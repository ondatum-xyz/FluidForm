"""Structural optimisation (issue #114): making printed parts stronger and lighter.

S1, this package so far: mechanical materials and load cases on a voxel
grid. The voxel finite-element solver (S2) and what builds on it follow;
see Docs/ROADMAP.md -> Structural Optimisation.

    from fluidform.physics import PLA, LoadCase, FixedSupport, Force, VoxelGrid

    part.mechanical = PLA
    case = LoadCase("bracket").add(
        FixedSupport(bolt_face_region),
        Force(hook_region, (0.0, -200.0, 0.0)),     # N
    )
    loads = case.rasterise(VoxelGrid.from_voxelizer(vox, scene.objects))

Units throughout: mm, N, MPa.
"""

from .materials import (
    G_MM_S2, LIBRARY, EOS_LIBRARY, MechanicalMaterial, get_material, list_materials,
    PLA, PETG, PA12, ALSI10MG, TI6AL4V, SS316L,
    EOS_ALSI10MG_AS_BUILT_Z, EOS_ALSI10MG_AS_BUILT_XY, EOS_ALSI10MG_T6_Z, EOS_ALSI10MG_T6_XY,
    EOS_ALSI10MG_STRESS_RELIEVED,
)
from .loads import (
    VoxelGrid, LoadCase, FixedSupport, Force, Pressure, Gravity, RasterisedLoads, region_distance,
)
from .fea import FEAResult, analyse, solve, voxelise

__all__ = [
    "G_MM_S2", "LIBRARY", "EOS_LIBRARY", "MechanicalMaterial", "get_material", "list_materials",
    "PLA", "PETG", "PA12", "ALSI10MG", "TI6AL4V", "SS316L",
    "EOS_ALSI10MG_AS_BUILT_Z", "EOS_ALSI10MG_AS_BUILT_XY", "EOS_ALSI10MG_T6_Z", "EOS_ALSI10MG_T6_XY",
    "EOS_ALSI10MG_STRESS_RELIEVED",
    "VoxelGrid", "LoadCase", "FixedSupport", "Force", "Pressure", "Gravity", "RasterisedLoads",
    "region_distance", "FEAResult", "analyse", "solve", "voxelise",
]
