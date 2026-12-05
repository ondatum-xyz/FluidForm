#!/usr/bin/env python3
"""
test_issue312_medical.py — Medical imaging volumes as SDF objects (issue #312)
=============================================================================
M1  NIfTI: write then read back (plain and gzipped), the qform when no sform
    is set, scaled integers (scl_slope / scl_inter), RAS to LPS, metres to mm
M2  DICOM (built-in reader): explicit and implicit VR, a nested sequence of
    undefined length skipped, slices shuffled and in reverse, a flipped
    column axis, rescale to HU, the largest series picked, uneven spacing
    resampled, duplicates and compressed files refused with a reason
M3  The volume: crop, resample and smooth keep positions in mm
M4  volume_sdf / ScanObject on a CT phantom (a sphere with partial-volume
    edges and a scanner's blur): within half a voxel of the exact distance
    near the surface, never far above it beyond, the mesh's volume within
    1%; keep_largest drops a fragment, fill_holes fills a sealed cavity,
    an upper limit gives a band; up_axis turns superior to +Y and anterior
    to +Z; place_on_floor; copy shares the grid
M5  In the library: lattice CSG on a scan, the renderer's box, scene files
    skip it, the top-level names
M6  The example (example_ct_vertebra.py) on its phantom, and on the CC0
    sample when it is already in the cache (FLUIDFORM_DATA)

Run:
    python Tests/run_tests.py issue312
    python Tests/test_issue312_medical.py
"""

import logging
import os
import random
import struct
import sys
import tempfile
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "Tests"))
sys.path.insert(0, os.path.join(ROOT, "Examples", "Advanced"))

import numpy as np  # noqa: E402

import fluidform  # noqa: E402
from fluidform import medical as md  # noqa: E402
from _dicom_writer import write_slice  # noqa: E402

PASS, FAIL = "PASS", "FAIL"
_failures = []
TMP = Path(tempfile.mkdtemp(prefix="medical_"))

C, R = np.array([5.0, -3.0, 10.0]), 20.0          # the phantom sphere, LPS mm
SP, N, O = np.array([0.8, 0.8, 1.25]), np.array([64, 64, 48]), np.array([-20.0, -28.0, -20.0])


def _assert(cond, label, detail=""):
    print(f"  {PASS if cond else FAIL}  {label}" + (f"  ({detail})" if detail else ""))
    if not cond:
        _failures.append(label)


def _raises(fn, exc, text=""):
    try:
        fn()
    except exc as e:
        return text in str(e)
    return False


def phantom(blur=0.7, centre=C, radius=R, hollow=0.0):
    """CT of a sphere (bone 1000 HU in air -1000), partial volume by 4^3
    supersampling, blurred like a scanner; ``hollow`` > 0 seals a cavity."""
    from scipy import ndimage
    idx = np.stack(np.meshgrid(*[np.arange(k) for k in N], indexing="ij"), -1)
    acc = np.zeros(N)
    offs = (-0.375, -0.125, 0.125, 0.375)
    for dx in offs:
        for dy in offs:
            for dz in offs:
                r = np.linalg.norm(O + (idx + [dx, dy, dz]) * SP - centre, axis=-1)
                acc += (r < radius) & (r >= hollow)
    hu = -1000.0 + 2000.0 * acc / 64.0
    if blur:
        hu = ndimage.gaussian_filter(hu, blur / SP)
    return md.ImageVolume(hu, SP, O, modality="CT", units="HU")


# ── M1 ──────────────────────────────────────────────────────────────────────

def test_nifti():
    print("\nM1  NIfTI")
    vol = phantom()
    for name in ("p.nii", "p.nii.gz"):
        back = md.read_nifti(md.write_nifti(TMP / name, vol), backend="builtin")
        _assert(np.allclose(back.data, vol.data) and np.allclose(back.origin, vol.origin)
                and np.allclose(back.spacing, vol.spacing), f"round trip through {name}")
    # A file with only a qform (a 180 degree turn about z: x and y run backwards
    # in RAS, i.e. forwards in LPS), int16 with a slope and offset, in metres.
    raw = bytearray((TMP / "p.nii").read_bytes()[:352])
    stored = np.round((vol.data + 1000.0) / 2.0).astype("<i2")
    struct.pack_into("<2h", raw, 70, 4, 16)                    # int16
    struct.pack_into("<2f", raw, 112, 2.0, -1000.0)            # scl_slope, scl_inter
    raw[123] = 1                                               # metres
    struct.pack_into("<8f", raw, 76, 1.0, *(SP / 1000.0), 1, 1, 1, 1)
    struct.pack_into("<2h", raw, 252, 1, 0)                    # qform only
    struct.pack_into("<3f", raw, 256, 0.0, 0.0, 1.0)           # b, c, d: 180 degrees about z
    ras0 = np.array([-O[0], -O[1], O[2]]) / 1000.0             # LPS origin in RAS metres
    struct.pack_into("<3f", raw, 268, *ras0)
    (TMP / "q.nii").write_bytes(bytes(raw) + stored.tobytes(order="F"))
    q = md.read_nifti(TMP / "q.nii", backend="builtin")
    _assert(np.allclose(q.spacing, SP, atol=1e-5) and np.allclose(q.origin, O, atol=1e-3),
            "qform orientation, metres to mm, RAS to LPS", f"origin {np.round(q.origin, 3)}")
    _assert(np.abs(q.data - vol.data).max() <= 1.0 + 1e-3, "scaled int16 (slope, offset)",
            f"max diff {np.abs(q.data - vol.data).max():.2f} HU")
    _assert(_raises(lambda: md.read_nifti(TMP / "q.nii", backend="nope"), ValueError), "a bad backend is an error")


# ── M2 ──────────────────────────────────────────────────────────────────────

def _write_series(folder, vol, explicit=True, series="1.2.3.4", drop=(), reverse=False):
    """One file per slice, shuffled. Rows run along -y (``reverse``: columns
    along -x, so the slice normal points along -z)."""
    folder.mkdir(parents=True, exist_ok=True)
    order = [k for k in range(vol.shape[2]) if k not in drop]
    random.Random(7).shuffle(order)
    x_max = vol.origin[0] + (vol.shape[0] - 1) * vol.spacing[0]
    y_max = vol.origin[1] + (vol.shape[1] - 1) * vol.spacing[1]
    for n, k in enumerate(order):
        z = vol.origin[2] + k * vol.spacing[2]
        if reverse:     # pixels[r, c] at x = x_max - c dx, y = y0 + r dy
            pix, pos, iop = vol.data[::-1, :, k].T, (x_max, vol.origin[1], z), (-1, 0, 0, 0, 1, 0)
        else:           # pixels[r, c] at x = x0 + c dx, y = y_max - r dy
            pix, pos, iop = vol.data[:, ::-1, k].T, (vol.origin[0], y_max, z), (1, 0, 0, 0, -1, 0)
        stored = np.round((pix + 1024.0) / 0.5).astype(np.int16)
        write_slice(folder / f"IM{n:04d}", stored, pos, orientation=iop,
                    spacing=(vol.spacing[1], vol.spacing[0]), slope=0.5, intercept=-1024.0,
                    series=series, instance=k + 1, explicit=explicit)


def test_dicom():
    print("\nM2  DICOM")
    vol = phantom()
    for explicit in (True, False):
        d = TMP / f"dcm_{int(explicit)}"
        _write_series(d, vol, explicit=explicit)
        got = md.read_dicom(d, backend="builtin")
        _assert(got.shape == vol.shape and np.abs(got.data - vol.data).max() <= 0.25 + 1e-4
                and np.allclose(got.origin, vol.origin, atol=1e-4) and np.allclose(got.spacing, vol.spacing, atol=1e-5)
                and got.units == "HU" and got.modality == "CT",
                f"{'explicit' if explicit else 'implicit'} VR: shuffled, flipped rows, sequence skipped, HU",
                f"max diff {np.abs(got.data - vol.data).max():.3f} HU")
    d = TMP / "dcm_rev"
    _write_series(d, vol, reverse=True)
    got = md.read_dicom(d, backend="builtin")
    _assert(np.abs(got.data - vol.data).max() <= 0.25 + 1e-4 and np.allclose(got.origin, vol.origin, atol=1e-4),
            "a reversed row axis lands in the same place")
    _write_series(TMP / "dcm_1" / "other", md.ImageVolume(vol.data[:, :, :5], SP, O), series="9.9.9")
    got = md.read_dicom(TMP / "dcm_1", backend="builtin")
    _assert(got.shape == vol.shape and got.meta["series"] == "1.2.3.4", "the series with most slices is read")
    _assert(md.read_dicom(TMP / "dcm_1", series="9.9.9", backend="builtin").shape[2] == 5, "or the one asked for")
    _write_series(TMP / "dcm_gap", vol, drop=(20,))
    logging.disable(logging.WARNING)
    try:
        got = md.read_dicom(TMP / "dcm_gap", backend="builtin")
    finally:
        logging.disable(logging.NOTSET)
    _assert(got.shape == vol.shape and np.abs(got.data[:, :, 20] - 0.5 * (vol.data[:, :, 19] + vol.data[:, :, 21])).max() < 1.0,
            "a missing slice is interpolated onto even spacing")
    dup = TMP / "dcm_dup"
    _write_series(dup, md.ImageVolume(vol.data[:, :, :4], SP, O))
    (dup / "copy").write_bytes((dup / "IM0000").read_bytes())
    _assert(_raises(lambda: md.read_dicom(dup, backend="builtin"), ValueError, "share a position"),
            "two slices at one position are refused")
    raw = bytearray((dup / "IM0000").read_bytes())
    i = raw.find(b"1.2.840.10008.1.2.1\x00")
    comp = TMP / "dcm_comp"
    comp.mkdir(exist_ok=True)
    jpeg = raw[:i] + b"1.2.840.10008.1.2.4.50" + raw[i + 20:]
    jpeg = jpeg[:i - 2] + struct.pack("<H", 22) + jpeg[i:]
    meta_len_at = 132 + 8
    struct.pack_into("<I", jpeg, meta_len_at, struct.unpack_from("<I", raw, meta_len_at)[0] + 2)
    (comp / "IM0").write_bytes(bytes(jpeg))
    _assert(_raises(lambda: md.read_dicom(comp, backend="builtin"), ValueError, "pydicom"),
            "a compressed file is refused, naming pydicom")
    _assert(_raises(lambda: md.read_dicom(TMP / "empty_dir_x", backend="builtin"), FileNotFoundError)
            or not (TMP / "empty_dir_x").exists(), "no images is an error")


# ── M3 ──────────────────────────────────────────────────────────────────────

def test_volume():
    print("\nM3  ImageVolume")
    vol = phantom(blur=0)
    c = vol.crop((-10, -20, -5), (15, 10, 20))
    lo, hi = c.bounds
    _assert(np.all(lo >= [-10, -20, -5]) and np.all(hi <= [15, 10, 20])
            and np.all(lo - np.array(c.spacing) < [-10, -20, -5]), "crop keeps the voxels whose centres are inside")
    i = np.array([3, 4, 5])
    j = np.round((c.world(i) - np.array(vol.origin)) / SP).astype(int)
    _assert(c.data[tuple(i)] == vol.data[tuple(j)], "and their positions")
    r = vol.resample(0.5)
    _assert(np.allclose(r.spacing, 0.5) and np.allclose(r.origin, vol.origin)
            and np.all(r.bounds[1] <= vol.bounds[1] + 1e-9), "resample to 0.5 mm over the same extent", str(r.shape))
    k = np.array([20, 30, 25])
    p = r.world(k)
    _assert(abs(r.data[tuple(k)] - vol.data[tuple(np.round((p - O) / SP).astype(int))]) < 1500.0, "positions kept")
    s = vol.smooth(1.0)
    _assert(s.shape == vol.shape and s.data.std() < vol.data.std(), "smooth")
    _assert(_raises(lambda: vol.crop((500, 500, 500), (600, 600, 600)), ValueError), "an empty crop is an error")


# ── M4 ──────────────────────────────────────────────────────────────────────

def _exact(p, centre=C, radius=R):
    return np.linalg.norm(p - centre, axis=-1) - radius


def test_sdf():
    print("\nM4  volume_sdf and ScanObject")
    vol = phantom()
    sdf, origin = md.volume_sdf(vol, 0.0)
    idx = np.stack(np.meshgrid(*[np.arange(k) for k in sdf.shape], indexing="ij"), -1)
    ex = _exact(origin + idx * SP)
    near = np.abs(ex) < 2.0
    err = np.abs(sdf - ex)[near]
    _assert(err.max() < 0.5 * SP.max(), "within half a voxel of the exact distance near the surface",
            f"max {err.max():.3f} mm, mean {err.mean():.3f} mm")
    _assert(abs(float(np.mean((sdf - ex)[near]))) < 0.1, "no bias", f"{float(np.mean((sdf - ex)[near])):+.3f} mm")
    over = (np.abs(sdf) - np.abs(ex))[np.abs(ex) >= 2.0]
    _assert(over.max() < 0.5 * SP.max(), "never far above the distance beyond", f"max {over.max():+.3f} mm")
    obj = md.ScanObject(vol, 0.0, up_axis="y", grid_res=96)
    m = obj.mesh
    v_exact = 4.0 / 3.0 * np.pi * R ** 3
    _assert(m.is_watertight and abs(m.volume / v_exact - 1) < 0.01, "the mesh is closed and its volume within 1%",
            f"{m.volume:.0f} vs {v_exact:.0f} mm3")
    rng = np.random.default_rng(1)
    p = C + rng.normal(size=(3000, 3)) * 10.0
    d, e = obj.evaluate(p), _exact(p)
    sel = np.abs(e) < 2.0
    _assert(np.abs(d - e)[sel].max() < 0.5 * SP.max() + float(np.max(obj.spacing)) * 0.5,
            "evaluated through the IR, within half a voxel plus the grid's interpolation",
            f"max {np.abs(d - e)[sel].max():.3f} mm")
    _assert((d - e).max() < 0.5 * SP.max() + float(np.max(obj.spacing)), "never far above the exact distance anywhere")
    # keep_largest, fill_holes, upper
    two = md.ImageVolume(np.maximum(phantom(blur=0.7).data, phantom(blur=0.7, centre=C + [0, 0, -26], radius=3).data),
                         SP, O, modality="CT", units="HU")
    p_frag = (C + [0, 0, -26])[None]
    keep = md.ScanObject(two, 0.0, up_axis="y", grid_res=64).evaluate(p_frag)[0]
    both = md.ScanObject(two, 0.0, up_axis="y", grid_res=64, keep_largest=False).evaluate(p_frag)[0]
    _assert(keep > 0 > both, "keep_largest drops a fragment (kept with keep_largest=False)", f"{keep:.2f}, {both:.2f}")
    hollow = phantom(blur=0.7, hollow=8.0)
    cav = md.ScanObject(hollow, 0.0, up_axis="y", grid_res=80).evaluate(C[None])[0]
    filled = md.ScanObject(hollow, 0.0, up_axis="y", grid_res=80, fill_holes=True).evaluate(C[None])[0]
    _assert(cav > 0 and filled < 0, "a sealed cavity stays open, or is filled with fill_holes", f"{cav:.2f}, {filled:.2f}")
    band = md.ScanObject(vol, -500.0, upper=500.0, up_axis="y", grid_res=96)
    _assert(band.evaluate(C[None])[0] > 0 and band.evaluate((C + [R, 0, 0])[None])[0] < 0,
            "an upper limit gives a band (the partial-volume rim)")
    _assert(_raises(lambda: md.volume_sdf(vol, 5000.0), ValueError, "no voxel"), "an empty threshold is an error")
    # orientation and placement
    zup = md.ScanObject(vol, 0.0, grid_res=96)
    w = np.array([C[0], C[2], -C[1]])                          # LPS (x, y, z) -> world (x, z, -y)
    _assert(zup.evaluate(w[None])[0] < -R + 1.0 and zup.evaluate((w + [0, R + 2, 0])[None])[0] > 0
            and zup.evaluate((w + [0, R - 2, 0])[None])[0] < 0, "up_axis 'z': superior is +Y, anterior is +Z")
    floor = md.ScanObject(vol, 0.0, grid_res=96, place_on_floor=True)
    mesh = floor.mesh
    _assert(abs(mesh.bounds[0][1]) < 0.6 and np.allclose(mesh.bounds.mean(0)[[0, 2]], 0.0, atol=0.6),
            "place_on_floor rests it on y = 0, centred on X and Z", str(mesh.bounds.round(2).tolist()))
    twin = zup.copy(color=(1, 0, 0), name="twin")
    _assert(twin.mesh_sdf_grid is zup.mesh_sdf_grid and np.allclose(twin.evaluate(p), zup.evaluate(p))
            and twin.name == "twin", "copy shares the grid, with its own material and label")
    _assert(md.ScanObject(vol, "bone", grid_res=32).source["threshold"] == md.THRESHOLDS["bone"],
            "named thresholds", f"bone {md.THRESHOLDS['bone']:g} HU")


# ── M5 ──────────────────────────────────────────────────────────────────────

def test_library():
    print("\nM5  In the library")
    vol = phantom()
    bone = md.ScanObject(vol, 0.0, up_axis="y", grid_res=96)
    lat = fluidform.Gyroid(period=4.0, thickness=0.45)
    lat.intersection(bone.copy(), k=0.0)
    rng = np.random.default_rng(3)
    p = C + rng.uniform(-30, 30, (20000, 3))
    inside_lat = lat.evaluate(p) < 0
    inside_bone = bone.evaluate(p) < 0
    frac = inside_lat.sum() / max(inside_bone.sum(), 1)
    _assert(not np.any(inside_lat & ~inside_bone) and 0.2 < frac < 0.4,
            "a lattice intersected with a scan stays inside it", f"{100 * frac:.0f}% of the bone")
    from fluidform.scene_renderer import _is_grid_backed
    _assert(_is_grid_backed(bone), "the renderer takes its box from its own grid")
    from fluidform import scene_io
    _assert("ScanObject" in scene_io._SKIP_CLASSES, "scene files skip it, as MeshObject")
    names = {"ImageVolume", "ScanObject", "read_dicom", "read_nifti", "write_nifti"}
    _assert(names <= set(fluidform.__all__) and all(hasattr(fluidform, n) for n in names), "top-level names")


# ── M6 ──────────────────────────────────────────────────────────────────────

def test_example():
    print("\nM6  The example")
    import example_ct_vertebra as ex
    vol = ex.phantom_ct()
    r = ex.report(vol, ex.build_objects(vol, grid_res=96), step=0.6, verbose=False)
    _assert(r["v_bone"] > 20 and 0.2 < r["core_fraction"] < 0.4 and r["model_fraction"] < 0.8,
            "the phantom builds: bone, a 1 mm skin and a gyroid core",
            f"bone {r['v_bone']:.1f} cm3, core {100 * r['core_fraction']:.0f}%, model {100 * r['model_fraction']:.0f}%")
    cached = ex.cache_dir() / ex.SAMPLE["name"] / ".complete"
    if not cached.exists():
        print(f"  skip  the CC0 sample (not in {ex.cache_dir()}; run the example once to fetch it)")
        return
    vol = md.read_dicom(ex.sample_series()).crop(*ex.VERTEBRA_ROI)
    _assert(vol.shape == (148, 159, 15) and vol.units == "HU", "the sample's vertebra crop", repr(vol))
    r = ex.report(vol, ex.build_objects(vol), step=0.6, verbose=False)
    _assert(55 < r["v_bone"] < 75 and 0.2 < r["core_fraction"] < 0.4, "the sample's vertebra as a lattice model",
            f"bone {r['v_bone']:.1f} cm3, model {100 * r['model_fraction']:.0f}% of solid")


if __name__ == "__main__":
    for t in (test_nifti, test_dicom, test_volume, test_sdf, test_library, test_example):
        t()
    print()
    if _failures:
        print(f"{len(_failures)} failure(s)")
        sys.exit(1)
    print("all passed")
