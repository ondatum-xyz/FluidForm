# Medical Imaging

`fluidform.medical` brings CT and MRI scans in as shapes. A scan is read as a volume of intensities (Hounsfield units for CT), cropped to the region you want, and thresholded into a `ScanObject`, which is a signed distance field like any other object. It renders, combines with lattices and CSG, and exports to STL and the other formats.

This is research-grade geometry. A global threshold is not a clinical segmentation, and nothing here is validated for diagnosis or for patient-specific devices. For regulated work, segment in a certified tool (Materialise Mimics, 3D Slicer with a validated workflow, and the like) and bring the result in as a mesh with `MeshObject`.

## Reading a scan

| Function | Reads |
|---|---|
| `read_dicom(path, series=None, backend="auto")` | A DICOM series: a directory (searched recursively) or a list of files. |
| `read_nifti(path, backend="auto")` | A NIfTI file, `.nii` or `.nii.gz`. |
| `write_nifti(path, volume)` | Writes a volume as NIfTI-1 (float32), for example a crop to share. |

Both readers are built in and need only NumPy:

- **DICOM:** uncompressed files (explicit or implicit VR little endian, and deflated), one slice per file, which is how most CT series are stored. A compressed series (JPEG, JPEG 2000, RLE) is handed to [pydicom](https://pydicom.github.io/) if it is installed, with pylibjpeg or gdcm for the codecs. Otherwise the error says what to install. Multi-frame files are not supported: convert them with `dcm2niix` and read the NIfTI file.
- **NIfTI:** single-file NIfTI-1, with the orientation from the sform, else the qform. Anything else (NIfTI-2, `.hdr`/`.img` pairs) is handed to [nibabel](https://nipy.org/nibabel/) if it is installed.

`pip install fluidform[medical]` installs both optional readers. Asking for one that isn't installed (`backend="pydicom"` or `backend="nibabel"`) raises an `ImportError` that names this extra.

For DICOM, the series with the most slices is read unless `series=` names a SeriesInstanceUID. Slices are ordered by their position along the slice normal, not by file name or instance number. CT values are rescaled to Hounsfield units. If the slice spacing is uneven (a missing slice), the stack is interpolated onto the median spacing, with a warning.

## The volume

Both readers return an `ImageVolume`:

| Attribute | Meaning |
|---|---|
| `data` | `(nx, ny, nz)` float32 intensities. |
| `spacing` | Voxel size along x, y and z, mm. |
| `origin` | Centre of voxel `(0, 0, 0)`, mm. |
| `modality`, `units` | `"CT"`, `"MR"` ... and `"HU"` when the values are Hounsfield units. |
| `meta` | The series UID and description, the number of slices, which reader was used, and how far off-axis the scan was. |

The volume is axis-aligned in the patient frame DICOM uses (LPS): +x towards the patient's left, +y posterior and +z superior, in millimetres from the scanner's origin. A scan stored in another order or direction is permuted and flipped into this frame. An oblique scan is aligned to the nearest axes with a warning (`meta["oblique_deg"]` says how far off it was). A gantry-tilted DICOM stack, whose slices step off their normal (each shifted along the column direction from the last), has a sheared grid: it is resampled onto an axis-aligned grid from the slices' own positions, with a warning, so every voxel stays where the scanner put it (`meta["sheared_deg"]` gives the tilt). A series whose slices have different orientations (a localiser mixed in), or whose positions don't lie on one line, is refused. `PixelSpacing` is read as DICOM defines it: the spacing between rows, then between columns.

| Method | Returns |
|---|---|
| `crop(lo, hi)` | The voxels whose centres lie in the box `lo..hi` (mm, LPS). |
| `resample(spacing)` | The volume on a grid of `spacing` mm (one number or three), trilinear. |
| `smooth(sigma)` | Gaussian smoothing, `sigma` in mm: takes the scanner's noise off before a threshold. |
| `world(index)` | The positions of voxel indices, mm. |

Crop first: a whole-body CT is hundreds of millions of voxels, and everything after the crop scales with its size.

## Thresholding to a shape

```text
ScanObject(volume, threshold="bone", upper=None, *, grid_res=160, keep_largest=True,
           fill_holes=False, up_axis="z", place_on_floor=False, **kwargs)
```

| Parameter | Meaning |
|---|---|
| `threshold` | The surface's intensity (HU for CT), or a name from `THRESHOLDS`: `"bone"` (250 HU) or `"skin"` (−500 HU). These are starting points only. Check the result against the images. |
| `upper` | Optional upper limit, which makes the solid a band (soft tissue between two values). |
| `grid_res` | Nodes per axis of the distance grid the shape keeps. At least 2. |
| `keep_largest` | Keep only the largest connected piece. This drops the scanner table, contrast-filled vessels, loose fragments and noise. |
| `fill_holes` | Fill cavities sealed off from outside, such as a bone's marrow. |
| `up_axis` | `'z'` (the default) turns the patient's superior axis to the scene's +Y and anterior to +Z, so the anatomy stands upright. `'y'` keeps LPS as it is. |
| `place_on_floor` | Centre the shape on X and Z and rest it on `y = 0`. |
| `**kwargs` | Material and label keywords, as on any object. |

How the distance is built (`volume_sdf`):

1. The solid is every voxel at or above the threshold (and at or below `upper`), then the largest piece and filled holes as asked. The volume is closed where it ends, so a crop through anatomy gives flat, closed faces.
2. The surface is found to sub-voxel accuracy from the intensities. A voxel whose intensity ramps through the threshold gives a surface point one Newton step away, which is where the partial-volume value puts the surface between voxels.
3. Within that ramp, the distance is the linear estimate (threshold − I) / |∇I|. Those values place the surface. Out to four voxels, every value is then replaced by the distance to the grid's own surface (its marching-cubes mesh: exact within about two voxels, a lower bound further out). Beyond that, it is the mask's Euclidean distance transform less a voxel diagonal. Every value is a lower bound on the distance to the surface the grid holds, which sphere tracing relies on: the voxels next to the surface are checked exactly, and if one is above its distance the whole grid is scaled down, which leaves the surface where it is.
4. The distance is resampled to `grid_res` nodes per axis over the solid's box plus a margin, the same representation `MeshObject` uses.

On a CT phantom (a 20 mm sphere scanned at 0.8 × 0.8 × 1.25 mm with partial volume and a scanner-like blur), the distance is within 0.38 mm of exact near the surface, with a bias of 0.04 mm, and the closed mesh's volume is within 0.6%. The suite `issue312_medical` checks this.

`copy(**kwargs)` gives another `ScanObject` of the same scan that shares the grid (no recomputation, no second copy in memory). It has its own material, label and operators, which is how one scan becomes a skin and a core:

```python
from fluidform import Gyroid, ScanObject, read_dicom

volume = read_dicom("scan/").crop((-60, -40, -238), (70, 100, -199)).smooth(0.7)
bone = ScanObject(volume, 150.0, fill_holes=True, place_on_floor=True)

skin = bone.copy(name="skin")
skin.thicken(2.0).intersection(bone.copy(), k=0.0)           # 1 mm inside the surface

core = Gyroid(period=4.0, thickness=0.45, name="core")
core.intersection(bone.copy(), k=0.0).subtraction(bone.copy().thicken(2.0), k=0.0)
```

`mesh` gives the grid's zero surface as a trimesh mesh. Scene files skip a `ScanObject`, as they skip a `MeshObject`: keep the scan and the script that thresholds it.

## Choosing a threshold

A threshold puts the surface where the intensity crosses one value. Things to know before trusting one:

- **Cancellous bone is not much denser than soft tissue.** In the example's lumbar vertebra, the cancellous bone of the body runs from about 150 to 250 HU. At 200 HU it falls apart into pockets that open into the spinal canal, and no hole filling can close them without filling the canal too. At 150 HU the body is solid and the canal stays open.
- **Contrast agent is as bright as bone.** In a CT angiogram, vessels filled with contrast sit at 250–400 HU. `keep_largest` separates them where they don't touch the bone.
- **Thin cortex blurs.** A cortex thinner than the slice spacing is averaged with what lies around it. The surface between slices is interpolated, not measured.
- **Noise roughens the surface.** `smooth(0.5–1.0)` before the threshold takes it off for a small loss of sharp detail.

## The example

`Examples/Features/example_ct_vertebra.py` takes one lumbar vertebra from an open CT and turns it into a print model: a 1 mm solid skin around a gyroid core (4 mm cell, about 29% solid).

The scan is a CT angiogram of the abdomen, published with a CC0 licence on Zenodo (doi:10.5281/zenodo.18225140): 107 slices of 512 × 512 at 0.879 mm, 2.5 mm apart. The example downloads it once (24.7 MB, checked against its published MD5) into `~/.cache/fluidform`, or `$FLUIDFORM_DATA` if set.

```bash
python Examples/Features/example_ct_vertebra.py --report
```

```text
  bone        93 x 50 x 99 mm box (with margin), 63.9 cm3 solid
  model       skin 1 mm: 18.1 cm3; gyroid core 4 mm cell: 13.4 cm3, 29% of the inside
  material    49% of a solid print
```

`--export DIR` writes STLs of the model and the bone, and `--render PATH` writes a picture of the model cut in half. `--phantom` uses a synthetic CT so the example runs without a download. `--dicom DIR --roi X0 Y0 Z0 X1 Y1 Z1` runs it on your own series, cropped to a box in the scan's LPS millimetres.
