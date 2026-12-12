# fluidform_core (spike)

Rust CPU evaluator for the scalar SDF tape built by `fluidform/ir/tape.py`.

    pip install maturin && (cd rust && maturin develop --release)
    cd rust/bench && python check_rs.py      # bitwise check vs numpy_eval
    python bench.py [sphere union50 mix120]  # ONLY=rand2M to skip the 256^3 grid
    python overhead.py                       # small-N call overhead

Features: `fast_hypot` (vectorised sqrt(x*x+y*y), not bitwise equal to np.hypot),
`ch128` / `ch1024` (chunk width; default 256).

`fidget_bench/` runs the same tape through fidget's VM and JIT (f32) for calibration:
`python bench/fidget_dump.py union50 && fidget_bench/target/release/fidget_bench union50.tape pts.f64 out.f32`.
