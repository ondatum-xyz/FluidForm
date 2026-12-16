# FluidForm: roadmap

What is open, and what was looked at and left out. Finished work is in [CHANGELOG.md](CHANGELOG.md); defects are
GitHub issues.

## Open

- **1.0.** Freeze the public API once it has held through a few releases with outside users. 1.0 also removes the
  deprecated names.
- **Cylindrical and polar `GridLattice`.** Near the axis the field is far steeper than a distance (slopes over
  1,000 for a 2 mm period), and unlike the TPMS lattices it has no divisor for that mapping. `lipschitz` reports it
  as unbounded.
- **`Scene.grid_detail`.** It isn't saved in scene files and has no control in the panel.

## Looked at and left out

- **A sparse SDF grid.** A dense grid is enough up to 512³ (512 MB). At 1024-equivalent pitch a block-sparse float16
  grid would take 100–450 MB against 4 GiB, but a lattice saves only 4–5×, and the mesher, the checks and the grid
  edits would each need a sparse path. Build it only when a real part needs a pitch finer than 512-equivalent for
  export, and then by extending the detail layer's layout (`grid_store.bake_detail`).
- **Marching one ray per pixel patch and interpolating the rest.** On a gyroid 5% of pixels at 4×4 patches and 12% at
  8×8 fall in patches that aren't uniform, which are the thin-wall silhouettes the renderer most needs to get right.
- **Segment tracing** (Galin et al., 2020). It needs a Lipschitz bound over a ray segment for every primitive; relaxed
  sphere tracing was the cheaper step and is in.
- **Hardware ray tracing over baked grids** (Söderlund et al., 2022), and **neural SDF compression**. Each is a
  different renderer or a heavy dependency, with nothing here that needs it.
