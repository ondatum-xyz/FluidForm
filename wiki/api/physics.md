# Structural optimisation

Voxel finite-element analysis, stress-graded lattices and topology optimisation,
imported from `fluidform.physics`. See [Structural optimisation](../Structural-Optimisation.md).

!!! warning "Experimental"
    `fluidform.physics` is experimental: its API may change between minor releases, and it may move to a
    separate package. If it moves, the old import keeps working, with a deprecation warning, for at
    least one release. Changes are listed in the changelog.

The materials (`PLA`, `PETG`, `PA12`, `ALSI10MG`, `TI6AL4V`, `SS316L` and the EOS
AlSi10Mg datasheet sets) are `MechanicalMaterial` instances; `list_materials()` names them.

## Materials

::: fluidform.physics.materials.MechanicalMaterial

::: fluidform.physics.materials.get_material

::: fluidform.physics.materials.list_materials

## Load cases

::: fluidform.physics.loads.LoadCase

::: fluidform.physics.loads.FixedSupport

::: fluidform.physics.loads.Force

::: fluidform.physics.loads.Pressure

::: fluidform.physics.loads.Gravity

::: fluidform.physics.loads.RemoteMass

::: fluidform.physics.loads.VoxelGrid

::: fluidform.physics.loads.RasterisedLoads

::: fluidform.physics.loads.region_distance

## Analysis

::: fluidform.physics.fea.analyse

::: fluidform.physics.fea.voxelise

::: fluidform.physics.fea.solve

::: fluidform.physics.fea.streamwise_solve

::: fluidform.physics.fea.FEAResult

::: fluidform.physics.modal.natural_frequencies

::: fluidform.physics.modal.ModalResult

## Stress-graded lattices

::: fluidform.physics.lattice.grade_lattice

::: fluidform.physics.lattice.GradedLattice

::: fluidform.physics.lattice.lattice_fit

::: fluidform.physics.lattice.fit_lattice

::: fluidform.physics.lattice.LatticeFit

## Topology optimisation

::: fluidform.physics.topology.optimise_topology

::: fluidform.physics.topology.case_weights

::: fluidform.physics.topology.TopologyResult

## Stress overlay

::: fluidform.physics.view.show_stress

::: fluidform.physics.view.clear_stress

::: fluidform.physics.view.field_at

::: fluidform.physics.view.stress_ramp

## Flow

Imported on its own: `from fluidform.physics import flow`. It needs the [Streamwise](https://github.com/ondatum-xyz/Streamwise) solver.

::: fluidform.physics.flow.analyse

::: fluidform.physics.flow.show_flow

::: fluidform.physics.flow.clear_flow

::: fluidform.physics.flow.show_lines

::: fluidform.physics.flow.show_slice

::: fluidform.physics.flow.show_volume

::: fluidform.physics.flow.clear_view

::: fluidform.physics.flow.show_panel

::: fluidform.physics.flow.FlowRange
