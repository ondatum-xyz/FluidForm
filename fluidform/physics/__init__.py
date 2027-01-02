"""Structural optimisation (issue #114): making printed parts stronger and lighter.

- ``materials``: mechanical materials (``PLA``, ``SS316L``, ... ; ``obj.mechanical``).
- ``loads``: load cases on a voxel grid (``LoadCase``, ``FixedSupport``, ``Force``,
  ``Pressure``, ``Gravity``).
- ``fea``: linear-elastic finite elements on the voxel grid (``analyse``, ``solve``):
  displacement, von Mises stress, safety factor, compliance.
- ``lattice``: stress-graded lattices (``grade_lattice``): a TPMS infill sized
  from place to place so its walls stay a safety factor below yield.
- ``topology``: topology optimisation (``optimise_topology``): the stiffest part
  in a design space for a given amount of material, optionally printable
  without supports.
- ``view``: a stress overlay (``show_stress``): an analysis drawn on the part.
- ``flow``: liquid flow through a part, solved by the optional Streamwise package and
  drawn on its walls (``from fluidform.physics import flow``; not loaded until then).

    from fluidform.physics import PLA, LoadCase, FixedSupport, Force, analyse

    part.mechanical = PLA
    case = LoadCase("bracket").add(
        FixedSupport(bolt_face_region),
        Force(hook_region, (0.0, -200.0, 0.0)),     # N
    )
    result = analyse(part, case)
    result.print_summary()

Units throughout: mm, N, MPa. Everything runs on the CPU (NumPy and SciPy).

Experimental: this module's API may change between minor releases, and it may move
to a separate package. If it moves, the old import keeps working, with a deprecation
warning, for at least one release.
"""

from .materials import (
    G_MM_S2, LIBRARY, EOS_LIBRARY, MechanicalMaterial, get_material, list_materials,
    PLA, PETG, PA12, ALSI10MG, TI6AL4V, SS316L,
    EOS_ALSI10MG_AS_BUILT_Z, EOS_ALSI10MG_AS_BUILT_XY, EOS_ALSI10MG_T6_Z, EOS_ALSI10MG_T6_XY,
    EOS_ALSI10MG_STRESS_RELIEVED,
)
from .loads import (
    VoxelGrid, LoadCase, FixedSupport, Force, Pressure, Gravity, RemoteMass, RasterisedLoads, region_distance,
)
from .fea import FEAResult, analyse, solve, streamwise_solve, voxelise
from .modal import ModalResult, natural_frequencies
from .lattice import GradedLattice, LatticeFit, fit_lattice, grade_lattice, lattice_fit
from .topology import TopologyResult, case_weights, optimise_topology
from .view import clear_stress, field_at, show_stress, stress_ramp

__all__ = [
    "G_MM_S2", "LIBRARY", "EOS_LIBRARY", "MechanicalMaterial", "get_material", "list_materials",
    "PLA", "PETG", "PA12", "ALSI10MG", "TI6AL4V", "SS316L",
    "EOS_ALSI10MG_AS_BUILT_Z", "EOS_ALSI10MG_AS_BUILT_XY", "EOS_ALSI10MG_T6_Z", "EOS_ALSI10MG_T6_XY",
    "EOS_ALSI10MG_STRESS_RELIEVED",
    "VoxelGrid", "LoadCase", "FixedSupport", "Force", "Pressure", "Gravity", "RasterisedLoads",
    "region_distance", "FEAResult", "analyse", "solve", "voxelise",
    "RemoteMass", "streamwise_solve", "natural_frequencies", "ModalResult",
    "GradedLattice", "LatticeFit", "fit_lattice", "grade_lattice", "lattice_fit",
    "TopologyResult", "optimise_topology", "case_weights",
    "show_stress", "clear_stress", "field_at", "stress_ramp",
]
