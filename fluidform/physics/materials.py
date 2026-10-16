"""Mechanical properties of print materials (structural optimisation, S1).

Beside an object's visual ``Material`` (a GPU struct of colour, roughness
and so on) sits a Python-side ``MechanicalMaterial``: what the structural
solver needs. Assign one with ``obj.mechanical = PLA`` (or
``get_material("pla")``). Nothing here is uploaded to the GPU or read by a
render kernel.

Units
-----
The structural package works in **mm, N, MPa** (N/mm²), the consistent set
FluidForm's geometry already uses: stiffness and strength in MPa, lengths in
mm, forces in N. The mass unit of that set is the tonne, so a density in
t/mm³ times an acceleration in mm/s² gives N/mm³. Densities are stored in the
familiar g/cm³ and converted by ``density_t_mm3``.

Values
------
Typical as-printed values from manufacturer data sheets and the literature,
for orientation and first-pass analysis only. They are **not design
allowables**: printed parts are anisotropic (FDM parts are much weaker
across layers than along them), and properties vary with machine, settings
and post-processing. The ``note`` on each material says which orientation
and condition the numbers describe.
"""

from dataclasses import dataclass
from typing import Dict, Tuple

# Standard gravity in the mm-N-t-s system: mm/s².
G_MM_S2 = 9810.0


@dataclass(frozen=True)
class MechanicalMaterial:
    """Isotropic linear-elastic material with a yield strength.

    Parameters
    ----------
    name : str
    youngs_modulus : float
        E, MPa.
    poisson_ratio : float
        ν, dimensionless, 0 <= ν < 0.5.
    yield_strength : float
        σ_y, MPa (0.2 % proof stress for metals, tensile strength at yield
        for polymers).
    density : float
        ρ, g/cm³.
    process : str
        How it is printed: "FDM", "SLS", "LPBF", ...
    note : str
        Orientation, condition and caveats for the values.
    """

    name: str
    youngs_modulus: float
    poisson_ratio: float
    yield_strength: float
    density: float
    process: str = ""
    note: str = ""
    # Optional datasheet values (None = not given). Units: MPa, %, W/(m K),
    # 1e-6/K, mm. Nothing in the structural solver reads these.
    ultimate_strength: float = None       # Rm, MPa
    elongation_pct: float = None          # A, %
    fatigue_strength: float = None        # MPa at ``fatigue_cycles``
    fatigue_cycles: float = None
    hardness_hbw: float = None
    thermal_conductivity: float = None    # W/(m K), room temperature
    cte_25_100c: float = None             # 1e-6/K
    min_wall_mm: float = None             # thinnest wall the process makes
    source: str = ""                      # datasheet and revision

    def __post_init__(self):
        if not self.youngs_modulus > 0.0:
            raise ValueError(f"{self.name}: Young's modulus must be positive (MPa)")
        if not 0.0 <= self.poisson_ratio < 0.5:
            raise ValueError(f"{self.name}: Poisson's ratio must be in [0, 0.5)")
        if not self.yield_strength > 0.0:
            raise ValueError(f"{self.name}: yield strength must be positive (MPa)")
        if not self.density > 0.0:
            raise ValueError(f"{self.name}: density must be positive (g/cm³)")

    @property
    def shear_modulus(self) -> float:
        """G = E / (2 (1 + ν)), MPa."""
        return self.youngs_modulus / (2.0 * (1.0 + self.poisson_ratio))

    @property
    def lame(self) -> Tuple[float, float]:
        """Lamé parameters (λ, μ) in MPa: what an isotropic hex element uses."""
        E, nu = self.youngs_modulus, self.poisson_ratio
        lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        return lam, self.shear_modulus

    @property
    def density_t_mm3(self) -> float:
        """Density in t/mm³, the mass unit consistent with mm, N and MPa
        (1 g/cm³ = 1e-9 t/mm³)."""
        return self.density * 1e-9

    def weight_n(self, volume_mm3: float, g: float = G_MM_S2) -> float:
        """Weight in N of `volume_mm3` of this material under gravity `g` (mm/s²)."""
        return self.density_t_mm3 * volume_mm3 * g


# ── Library ────────────────────────────────────────────────────────────────

PLA = MechanicalMaterial(
    "PLA", youngs_modulus=3500.0, poisson_ratio=0.36, yield_strength=50.0, density=1.24,
    process="FDM", note="In-plane (XY), 100 % infill; across layers (Z) expect roughly half the strength")
PETG = MechanicalMaterial(
    "PETG", youngs_modulus=2100.0, poisson_ratio=0.38, yield_strength=45.0, density=1.27,
    process="FDM", note="In-plane (XY), 100 % infill; tougher but less stiff than PLA, weaker in Z")
PA12 = MechanicalMaterial(
    "PA12", youngs_modulus=1700.0, poisson_ratio=0.39, yield_strength=46.0, density=1.01,
    process="SLS", note="Nylon 12, as sintered; close to isotropic, slightly weaker in Z")
ALSI10MG = MechanicalMaterial(
    "AlSi10Mg", youngs_modulus=70000.0, poisson_ratio=0.33, yield_strength=230.0, density=2.67,
    process="LPBF", note="Stress relieved; as-built yield is higher (~270 MPa) but less ductile")
TI6AL4V = MechanicalMaterial(
    "Ti-6Al-4V", youngs_modulus=110000.0, poisson_ratio=0.34, yield_strength=880.0, density=4.43,
    process="LPBF", note="Stress relieved or HIPed; as-built is stronger but brittle")
SS316L = MechanicalMaterial(
    "316L", youngs_modulus=190000.0, poisson_ratio=0.30, yield_strength=470.0, density=7.99,
    process="LPBF", note="As built; annealing lowers yield towards wrought values (~250 MPa)")

# EOS Aluminium AlSi10Mg on an EOS M 290, 30 um layers: one entry per condition and
# build orientation of the EOS process data sheet (Z = vertical, XY = horizontal).
# EOS gives no Young's modulus, so E is the typical 70 GPa of ALSI10MG above and
# Poisson's ratio is carried over; density is EOS's lower bound (>= 2.67 g/cm3).
# Yield is Rp0.2, per EN ISO 6892-1 on turned samples at room temperature.
_EOS_SRC = ("EOS Aluminium AlSi10Mg process data sheet, EOS M 290 / 30 um "
            "(status 16.10.2026, last changed 24.08.2026)")


def _eos(name, yield_mpa, rm, a_pct, k, hbw, note, fatigue=None):
    return MechanicalMaterial(
        name, youngs_modulus=70000.0, poisson_ratio=0.33, yield_strength=yield_mpa,
        density=2.67, process="LPBF", note=note, ultimate_strength=rm, elongation_pct=a_pct,
        thermal_conductivity=k, cte_25_100c=20.0, hardness_hbw=hbw, min_wall_mm=0.4,
        fatigue_strength=fatigue, fatigue_cycles=2.0e7 if fatigue else None, source=_EOS_SRC)


EOS_ALSI10MG_AS_BUILT_Z = _eos(
    "AlSi10Mg EOS as built Z", 233.0, 466.0, 6.3, 100.0, 114.0,
    "As manufactured, vertical build. Fatigue: EOS's 110 MPa at 2e7 cycles (fully reversed, "
    "turned samples, no heat treatment; orientation not stated).", fatigue=110.0)
EOS_ALSI10MG_AS_BUILT_XY = _eos(
    "AlSi10Mg EOS as built XY", 270.0, 461.0, 10.2, 110.0, 114.0,
    "As manufactured, horizontal build. Fatigue as for the Z build (orientation not stated).",
    fatigue=110.0)
EOS_ALSI10MG_T6_Z = _eos(
    "AlSi10Mg EOS T6 Z", 250.0, 310.0, 11.0, 165.0, 105.0,
    "EOS T6 (530 C 30 min water quench; 165 C 6 h), vertical build.")
EOS_ALSI10MG_T6_XY = _eos(
    "AlSi10Mg EOS T6 XY", 260.0, 320.0, 11.0, 155.0, 105.0,
    "EOS T6 (530 C 30 min water quench; 165 C 6 h), horizontal build.")
EOS_ALSI10MG_STRESS_RELIEVED = _eos(
    "AlSi10Mg EOS stress relieved", 200.0, 310.0, 9.0, 160.0, None,
    "Stress relieved 90 min at 270 C; orientation not specified by EOS. Conductivity is "
    "the lower of EOS's 160 (vertical) and 165 (horizontal) W/(m K).")
LIBRARY: Dict[str, MechanicalMaterial] = {
    m.name.lower(): m for m in (PLA, PETG, PA12, ALSI10MG, TI6AL4V, SS316L)
}


#: Datasheet-sourced conditions. Kept apart from ``LIBRARY`` (the six generic
#: orientation materials); ``get_material`` finds both.
EOS_LIBRARY: Dict[str, MechanicalMaterial] = {
    m.name.lower(): m for m in (
        EOS_ALSI10MG_AS_BUILT_Z, EOS_ALSI10MG_AS_BUILT_XY, EOS_ALSI10MG_T6_Z,
        EOS_ALSI10MG_T6_XY, EOS_ALSI10MG_STRESS_RELIEVED)
}


def list_materials():
    """Names of the library materials."""
    return [m.name for m in LIBRARY.values()]


def get_material(name: str) -> MechanicalMaterial:
    """Library material by name, case- and punctuation-insensitive
    ("ti6al4v", "Ti-6Al-4V" and "TI 6AL 4V" are the same)."""
    key = "".join(c for c in name.lower() if c.isalnum())
    for k, m in {**LIBRARY, **EOS_LIBRARY}.items():
        if "".join(c for c in k if c.isalnum()) == key:
            return m
    raise KeyError(f"No material {name!r}; known: {', '.join(list_materials() + [m.name for m in EOS_LIBRARY.values()])}")
