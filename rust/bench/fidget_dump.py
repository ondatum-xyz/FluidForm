import sys, numpy as np
from fluidform.ir import tape as T, numpy_eval
from scenes import SCENES
node = SCENES[sys.argv[1]](); tp = T.build(node)
with open(f"{sys.argv[1]}.tape", "w") as f:
    f.write(f"{tp.n_slots} {tp.out_slot}\n")
    for s, v in tp.consts: f.write(f"c {int(s)} {float(v)!r}\n")
    for (op, d, a, b, c), imm in zip(tp.ops, tp.imms): f.write(f"{op} {d} {a} {b} {c} {float(imm)!r}\n")
p = np.random.default_rng(0).uniform(-2, 2, (2_000_000, 3))
p.tofile("pts.f64"); np.save(f"{sys.argv[1]}_ref.npy", numpy_eval.evaluate(node, p))
