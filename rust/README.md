# Spike: compiled kernels (not for merge)

`ff_kernels/` is a PyO3 + rayon extension with `HexOperator`, a drop-in for
`fluidform.physics.fea._System.apply`. Build into a venv with
`cd rust/ff_kernels && maturin develop --release`, then select it with
`FLUIDFORM_FEA_KERNEL=rust` (threaded, used only above 60k elements) or `rust1`
(one thread); the default `numpy` is unchanged.

`bench/fea_bench.py` checks it against NumPy and times the operator and a full
solve; `bench/simp_bench.py <simple|lattice>` compares `mesh_simplify.simplify`
with fast-simplification, pymeshlab, pyfqmr and meshoptimizer.
