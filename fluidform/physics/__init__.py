"""Structural optimisation (issue #114): making printed parts stronger and lighter.

S1: mechanical materials and load cases on a voxel grid. S2: the voxel
finite-element solver (``VoxelFEA``, float64 on CPU, float32 on GPU), S3: its
validation against closed-form solutions (``validation``). S4: TPMS lattice
homogenisation and the stress-graded lattice optimiser (``lattice``,
``graded``). S5: SIMP topology optimisation (``topopt``). See
Docs/ROADMAP.md -> Structural Optimisation.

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
from .fea import VoxelFEA, FEAResult
from . import validation
from .lattice import GibsonAshby, homogenise, fit_gibson_ashby, TPMS
from .topopt import SIMP, DesignDomain, CaseLoads
from .graded import GradedLatticeOptimiser
from .loads import (
    VoxelGrid, LoadCase, FixedSupport, Force, Pressure, Gravity, RasterisedLoads, region_distance,
)

__all__ = [
    "VoxelFEA", "FEAResult", "validation", "GibsonAshby", "homogenise", "fit_gibson_ashby", "TPMS",
    "SIMP", "DesignDomain", "CaseLoads", "GradedLatticeOptimiser",
    "G_MM_S2", "LIBRARY", "EOS_LIBRARY", "MechanicalMaterial", "get_material", "list_materials",
    "PLA", "PETG", "PA12", "ALSI10MG", "TI6AL4V", "SS316L",
    "EOS_ALSI10MG_AS_BUILT_Z", "EOS_ALSI10MG_AS_BUILT_XY", "EOS_ALSI10MG_T6_Z", "EOS_ALSI10MG_T6_XY",
    "EOS_ALSI10MG_STRESS_RELIEVED",
    "VoxelGrid", "LoadCase", "FixedSupport", "Force", "Pressure", "Gravity", "RasterisedLoads",
    "region_distance",
]
