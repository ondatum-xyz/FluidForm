"""
Advanced: A Vertebra from a CT Scan, Printed with a Lattice Core
================================================================
From a hospital scan to a printable anatomical model, without a mesh in
between. A CT series (DICOM) is read as a volume of Hounsfield units, one
lumbar vertebra is cropped out of it, and a bone threshold turns it into a
signed distance field (`ScanObject`). From there it is geometry like any
other: here it becomes a model with a 1 mm solid skin, standing in for the
cortex, around a gyroid core standing in for the cancellous bone, the way a
teaching or surgical-planning model is often printed so that it is light,
cuts and drills more like bone than a solid print does, and uses less
material.

The scan
--------
An open CT angiogram of the abdomen, published with a CC0 licence (no
copyright): Zenodo record 18225140, doi:10.5281/zenodo.18225140, "PCIR
Dataset 98890234_20010101 Series 7", 107 axial slices of 512 x 512 at
0.879 mm, 2.5 mm apart. It is downloaded once (24.7 MB, checked against its
published MD5) into ``~/.cache/fluidform`` (or ``$FLUIDFORM_DATA``). The
vertebra is the one between the discs at about z = -236 and -200 mm in the
scanner's frame, cropped to a 130 x 140 x 39 mm box around the spine.

Numbers and assumptions
-----------------------
    threshold   150 HU after a 0.7 mm Gaussian smoothing (the scanner's
                noise would otherwise roughen the surface). The cancellous
                bone of this vertebral body runs from about 150 to 250 HU: at
                200 HU it falls apart into pockets that open into the spinal
                canal, which no hole filling can close without filling the
                canal too. The discs and muscle are well below 150 HU. The
                largest connected piece is kept (it drops the contrast-filled
                aorta and the next vertebra's spinous process) and the sealed
                pockets left are filled. A global
                threshold is not a clinical segmentation: the cortex is thin
                next to the 2.5 mm slice spacing, so the surface between
                slices is interpolated, and the cut faces at the discs are
                flat where the crop closes them.
    skin        1.0 mm, inward from the bone's surface (the solid between the
                surface and a copy of it 1 mm in).
    core        skeletal gyroid, 4 mm cell, about 29% solid, struts about
                1 mm: open, so unfused powder or uncured resin drains.
    geometry    the distance field is resampled to 160 nodes along each axis
                (about 0.6 mm); its surface is within half a voxel
                of the threshold's.

This is a model, not a device: nothing here is validated for diagnosis or
for patient-specific implants. For regulated work, segment in a certified
tool and keep FluidForm for the geometry that follows.

Run:
    python Examples/Advanced/example_ct_vertebra.py                # interactive
    python Examples/Advanced/example_ct_vertebra.py --report       # volumes, no window
    python Examples/Advanced/example_ct_vertebra.py --export DIR   # STL of the model and the bone
    python Examples/Advanced/example_ct_vertebra.py --render out.png [--quick]
    python Examples/Advanced/example_ct_vertebra.py --phantom ...  # a synthetic CT, no download
    python Examples/Advanced/example_ct_vertebra.py --dicom DIR --roi X0 Y0 Z0 X1 Y1 Z1 ...  # your own scan
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from fluidform import BuildVolume, Camera, Gyroid, ImageVolume, MarchingCubes, Scene, ScanObject, read_dicom

# ── The scan ────────────────────────────────────────────────────────────────

SAMPLE = dict(
    url="https://zenodo.org/records/18225140/files/PCIR_98890234_20010101_7.zip?download=1",
    md5="e25e4a734cb7ffee4b0ccd96e7df358c", size=24_658_025,
    doi="10.5281/zenodo.18225140", licence="CC0 1.0", name="pcir_98890234_series7",
)
#: The vertebra in the sample's frame (LPS, mm): between two discs.
VERTEBRA_ROI = ((-60.0, -40.0, -238.0), (70.0, 100.0, -199.0))
THRESHOLD = 150.0         # HU
SKIN = 1.0                # mm
CELL = 4.0                # mm, gyroid period
GYROID_T = 0.45           # skeletal gyroid level: about 29% solid
GRID_RES = 160
SMOOTH = 0.7              # mm, Gaussian sigma before the threshold


def cache_dir() -> Path:
    return Path(os.environ.get("FLUIDFORM_DATA") or Path.home() / ".cache" / "fluidform")


def sample_series(cache: Path | None = None) -> Path:
    """The sample CT series' directory, downloaded and checked on first use."""
    root = (cache or cache_dir()) / SAMPLE["name"]
    done = root / ".complete"
    if done.exists():
        return root
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "series.zip"
    if not archive.exists() or archive.stat().st_size != SAMPLE["size"]:
        print(f"  downloading the sample CT ({SAMPLE['size'] / 1e6:.1f} MB, {SAMPLE['licence']}, "
              f"doi:{SAMPLE['doi']}) to {root}")
        part = archive.with_suffix(".part")
        with urllib.request.urlopen(SAMPLE["url"], timeout=60) as r, open(part, "wb") as fh:
            while chunk := r.read(1 << 20):
                fh.write(chunk)
        part.replace(archive)
    digest = hashlib.md5(archive.read_bytes()).hexdigest()
    if digest != SAMPLE["md5"]:
        archive.unlink()
        raise RuntimeError(f"the sample's checksum is {digest}, expected {SAMPLE['md5']}: download again")
    with zipfile.ZipFile(archive) as z:
        for member in z.namelist():                     # nothing may land outside root
            target = (root / member).resolve()
            if root.resolve() not in target.parents:
                raise RuntimeError(f"the sample archive has an unsafe path: {member}")
        z.extractall(root)
    archive.unlink()
    done.write_text(SAMPLE["md5"])
    return root


def phantom_ct(seed: int = 0) -> ImageVolume:
    """A synthetic lumbar-vertebra-like CT, for running without a download:
    an elliptic body (cortex 900 HU, cancellous 300 HU) with a posterior arch
    and a spinous process, in soft tissue (40 HU), blurred like a scanner and
    with noise. Same frame and spacing as the sample's crop."""
    from scipy import ndimage
    sp = np.array([0.8789, 0.8789, 2.5])
    lo, hi = np.array(VERTEBRA_ROI[0]), np.array(VERTEBRA_ROI[1])
    n = np.floor((hi - lo) / sp).astype(int) + 1
    x, y, z = np.meshgrid(*(lo[a] + np.arange(n[a]) * sp[a] for a in range(3)), indexing="ij")
    cx, cy, cz = 5.0, 15.0, -219.0
    body = np.hypot((x - cx) / 22.0, (y - cy) / 17.0) - 1.0
    body = np.maximum(body * 17.0, np.abs(z - cz) - 13.0)
    arch = np.hypot(x - cx, y - (cy + 30.0)) - 13.0
    arch = np.maximum(np.abs(arch) - 3.0, np.maximum(np.abs(z - cz) - 8.0, cy + 17.0 - y))
    spine = np.maximum(np.maximum(np.abs(x - cx) - 3.5, np.abs(z - cz) - 8.0),
                       np.maximum(cy + 40.0 - y, y - (cy + 68.0)))
    bone = np.minimum(np.minimum(body, arch), spine)
    hu = np.where(bone < 0, np.where(bone > -1.2, 900.0, 300.0), 40.0).astype(np.float32)
    hu = ndimage.gaussian_filter(hu, 0.7 / sp)
    hu += np.random.default_rng(seed).normal(0.0, 15.0, hu.shape).astype(np.float32)
    return ImageVolume(hu, tuple(sp), tuple(lo), modality="CT", units="HU", meta=dict(source="phantom"))


def load_volume(args) -> ImageVolume:
    if args.phantom:
        return phantom_ct()
    if args.dicom:
        vol = read_dicom(args.dicom)
        return vol.crop(args.roi[:3], args.roi[3:]) if args.roi else vol
    vol = read_dicom(sample_series())
    return vol.crop(*VERTEBRA_ROI)


# ── The model ───────────────────────────────────────────────────────────────

def build_objects(volume: ImageVolume, threshold=THRESHOLD, skin=SKIN, cell=CELL, level=GYROID_T,
                  grid_res=GRID_RES):
    """(bone, skin, core): the thresholded bone, the skin inside its surface,
    and the gyroid core inside the skin, all resting on y = 0."""
    volume = volume.smooth(SMOOTH)                # scanner noise off the surface
    bone = ScanObject(volume, threshold, grid_res=grid_res, fill_holes=True, place_on_floor=True,
                      color=(0.89, 0.85, 0.76), roughness=0.55, name="bone")
    # The skin: the band 2 x skin wide around the surface, kept inside it.
    shell = bone.copy(color=(0.93, 0.89, 0.80), roughness=0.5, name="skin")
    shell.thicken(2.0 * skin).intersection(bone.copy(), k=0.0)
    # The core: the gyroid inside the bone, less that band.
    core = Gyroid(period=cell, thickness=level, lattice_type="skeletal",
                  color=(0.80, 0.74, 0.64), roughness=0.6, name="lattice core")
    core.intersection(bone.copy(), k=0.0).subtraction(bone.copy().thicken(2.0 * skin), k=0.0)
    return bone, shell, core


def report(volume: ImageVolume, objects, step=0.4, verbose=True):
    """Volumes (cm^3) of the bone and the model, and the core's solid fraction,
    counted on a ``step`` mm grid."""
    bone, shell, core = objects
    lo, hi = bone.bounds_min.to_numpy(), bone.bounds_max.to_numpy()
    axes = [np.arange(lo[a], hi[a], step) for a in range(3)]
    p = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    cc = step ** 3 / 1000.0
    v_bone = float((bone.evaluate(p) < 0).sum()) * cc
    v_skin = float((shell.evaluate(p) < 0).sum()) * cc
    v_core = float((core.evaluate(p) < 0).sum()) * cc
    v_inside = v_bone - v_skin
    out = dict(size=(hi - lo).tolist(), v_bone=v_bone, v_skin=v_skin, v_core=v_core,
               core_fraction=v_core / v_inside if v_inside > 0 else 0.0,
               model_fraction=(v_skin + v_core) / v_bone, volume=repr(volume))
    if verbose:
        print("\nA vertebra from a CT, as a lattice model")
        print(f"  scan        {volume!r}, {volume.meta.get('description') or volume.meta.get('source', '')}")
        print(f"  threshold   {THRESHOLD:g} HU; grid {bone.res} nodes per axis "
              f"({float(max(bone.spacing)):.2f} mm)")
        s = out["size"]
        print(f"  bone        {s[0]:.0f} x {s[1]:.0f} x {s[2]:.0f} mm box (with margin), "
              f"{v_bone:.1f} cm3 solid")
        print(f"  model       skin {SKIN:g} mm: {v_skin:.1f} cm3; gyroid core {CELL:g} mm cell: "
              f"{v_core:.1f} cm3, {100 * out['core_fraction']:.0f}% of the inside")
        print(f"  material    {100 * out['model_fraction']:.0f}% of a solid print")
    return out


# ── Scene ───────────────────────────────────────────────────────────────────

def build_scene(volume, *, headless=False, res=(1280, 720), show_controls=True, cut=False, **scene_kw):
    bone, shell, core = build_objects(volume)
    parts = [shell, core]
    lo, hi = bone.bounds_min.to_numpy(), bone.bounds_max.to_numpy()
    if cut:      # cut the model on its mid-sagittal plane to show the core
        from fluidform import Box
        mid = 0.5 * (lo[0] + hi[0])
        for part in parts:
            part.subtraction(Box(center=(mid + 100.0, 0.5 * (lo[1] + hi[1]), 0.0),
                                 bounds=(100.0, 200.0, 200.0)), k=0.0)
    c = 0.5 * (lo + hi)
    span = float(np.max(hi - lo))
    camera = Camera(pos=(c[0] + 0.85 * span, c[1] + 0.65 * span, c[2] + 0.75 * span), target=tuple(c))
    build_volume = None if headless else BuildVolume(center=[0.0, c[1], 0.0], size=[span * 1.6] * 3, shape="box")
    scene_kw.setdefault("theme", "Classic")
    return Scene(name="CT Vertebra", res=res, camera=camera, objects=parts, build_volume=build_volume,
                 show_controls=show_controls, headless=headless, **scene_kw)


def render(path, quick=False, volume=None):
    """A headless path-traced picture of the model cut in half. ``volume``
    defaults to the sample scan if it has been downloaded (``--report`` fetches
    it), else the phantom."""
    if volume is None:
        if (cache_dir() / SAMPLE["name"] / ".complete").exists():
            volume = load_volume(_args([]))
        else:
            print("  the sample scan is not downloaded (run --report once): rendering the phantom")
            volume = phantom_ct()
    res, spp = ((800, 500), 24) if quick else ((1600, 1000), 256)
    scene = build_scene(volume, headless=True, res=res, show_controls=False, cut=True,
                        background_color=(0.02, 0.02, 0.03), use_gradient=False)
    scene.show_bbox = False
    scene.show_floor = False
    scene.set_skylight(color=(0.8, 0.85, 0.9), intensity=0.35)
    scene.set_sun_lighting(direction=(0.6, 0.7, -0.4), color=(1.0, 0.97, 0.92), intensity=3.0)
    scene.render_mode = "full"
    scene.save_image(path, samples=spp, bounces=4)
    print(f"  wrote {path}")


def export(volume, directory, resolution=320):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    bone, shell, core = build_objects(volume)
    written = []
    for name, objs in (("vertebra_lattice_model.stl", [shell, core]), ("vertebra_bone.stl", [bone])):
        scene = Scene(name=name, objects=objs, headless=True, build_volume=None)
        path = str(directory / name)
        if MarchingCubes.export_sdf_to_stl(scene, path, resolution=resolution) is not None:
            written.append(path)
            print(f"  wrote {path}")
    return written


def _args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[1])
    ap.add_argument("--report", action="store_true", help="print the volumes and exit")
    ap.add_argument("--export", metavar="DIR", help="write the model and the bone to STL and exit")
    ap.add_argument("--render", metavar="PATH", help="write a picture of the model cut in half and exit")
    ap.add_argument("--quick", action="store_true", help="with --render: small and fast")
    ap.add_argument("--phantom", action="store_true", help="a synthetic CT instead of the sample (no download)")
    ap.add_argument("--dicom", metavar="DIR", help="your own CT series instead of the sample")
    ap.add_argument("--roi", type=float, nargs=6, metavar="MM", help="with --dicom: crop box x0 y0 z0 x1 y1 z1 (LPS mm)")
    return ap.parse_args(argv)


if __name__ == "__main__":
    args = _args()
    vol = load_volume(args)
    if args.report:
        report(vol, build_objects(vol))
    elif args.export:
        export(vol, args.export)
    elif args.render:
        render(args.render, quick=args.quick, volume=vol)
    else:
        report(vol, build_objects(vol))
        build_scene(vol).start()
    sys.exit(0)
