"""EOS AlSi10Mg (EOS M 290, 30 um) datasheet entries: values as printed in the process
data sheet (status 16.10.2026), and lookup through get_material."""
import pytest

from fluidform.physics import (
    ALSI10MG, EOS_LIBRARY, LIBRARY, get_material, list_materials,
    EOS_ALSI10MG_AS_BUILT_Z, EOS_ALSI10MG_AS_BUILT_XY, EOS_ALSI10MG_T6_Z,
    EOS_ALSI10MG_T6_XY, EOS_ALSI10MG_STRESS_RELIEVED,
)


@pytest.mark.parametrize("m, rp02, rm, a, k", [
    (EOS_ALSI10MG_AS_BUILT_Z, 233, 466, 6.3, 100),
    (EOS_ALSI10MG_AS_BUILT_XY, 270, 461, 10.2, 110),
    (EOS_ALSI10MG_T6_Z, 250, 310, 11, 165),
    (EOS_ALSI10MG_T6_XY, 260, 320, 11, 155),
    (EOS_ALSI10MG_STRESS_RELIEVED, 200, 310, 9, 160),
])
def test_datasheet_values(m, rp02, rm, a, k):
    assert (m.yield_strength, m.ultimate_strength, m.elongation_pct,
            m.thermal_conductivity) == (rp02, rm, a, k)
    assert m.density == 2.67 and m.min_wall_mm == 0.4 and m.cte_25_100c == 20.0
    assert "EOS" in m.source and m.process == "LPBF"


def test_fatigue_only_where_eos_gives_it():
    assert EOS_ALSI10MG_AS_BUILT_Z.fatigue_strength == 110.0
    assert EOS_ALSI10MG_AS_BUILT_Z.fatigue_cycles == 2.0e7
    assert EOS_ALSI10MG_T6_Z.fatigue_strength is None


def test_generic_library_unchanged_and_lookup_finds_both():
    assert len(LIBRARY) == 6 and ALSI10MG.yield_strength == 230.0
    assert get_material("AlSi10Mg EOS T6 XY") is EOS_ALSI10MG_T6_XY
    assert get_material("alsi10mg") is ALSI10MG
    assert len(EOS_LIBRARY) == 5 and len(list_materials()) == 6
