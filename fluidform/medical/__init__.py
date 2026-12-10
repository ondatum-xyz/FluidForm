"""Medical imaging volumes (CT, MRI) as signed distance fields (issue #312).

A scan comes in as an `ImageVolume`: a 3-D array of intensities (Hounsfield
units for CT) on a regular grid, with its voxel spacing and position in
millimetres, axis-aligned in the patient frame DICOM uses (LPS: +x towards
the patient's left, +y posterior, +z superior).

* `read_nifti` reads a NIfTI-1 file (``.nii``, ``.nii.gz``) with NumPy alone,
  and hands anything else (NIfTI-2) to nibabel when it is installed.
* `read_dicom` reads a DICOM series (a directory, or a list of files) with a
  built-in reader for uncompressed files, and hands a compressed series to
  pydicom when it is installed (with pylibjpeg or gdcm for the codecs).
* `ImageVolume.crop`, `.resample` and `.smooth` cut a region of interest and
  bring the grid to a sensible size before anything else.
* `ScanObject` thresholds a volume into a shape: everything at or above
  ``threshold`` (and at or below ``upper``) is solid. The distance is the
  intensity's own linear estimate within a voxel or so of the surface, so the
  surface sits between voxels where the partial-volume intensity puts it, and
  an exact Euclidean distance transform of the mask further out. The result
  is a `MeshObject`-style distance grid, so it renders, combines with lattices
  and CSG, and exports like any other object.

This is research-grade geometry. A global threshold is not a clinical
segmentation: nothing here is validated for diagnosis or for patient-specific
devices. For regulated work, segment in Mimics, 3D Slicer or similar, and
bring the result in as a mesh (`MeshObject`) or a label volume.
"""

from .volume import ImageVolume
from .readers import read_dicom, read_nifti, write_nifti
from .scan import THRESHOLDS, ScanObject, volume_sdf

__all__ = ["ImageVolume", "ScanObject", "THRESHOLDS", "read_dicom", "read_nifti", "volume_sdf",
           "write_nifti"]
