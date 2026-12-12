"""Interactive edit loop: change one parameter, re-evaluate 10k / 100k points.

Compares NumPy re-evaluation, tape rebuild + Rust, and a structure-keyed cached
tape (tape.build(params_as_slots=True)) where an edit only refills the consts.
"""
import dataclasses, subprocess, time, sys
import numpy as np
import fluidform_core
from fluidform.ir import numpy_eval, tape as T, nodes as n
from scenes import SCENES


def edit(node, path, attr, val):
    """A copy of the tree with node-at-path's attr replaced (path: 'a'/'b'/'child' steps)."""
    if not path:
        return dataclasses.replace(node, **{attr: val})
    return dataclasses.replace(node, **{path[0]: edit(getattr(node, path[0]), path[1:], attr, val)})


def best(fn, reps):
    out = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); out.append(time.perf_counter() - t0)
    return min(out), float(np.median(out))


def main():
    print("load:", subprocess.check_output(["uptime"]).decode().strip(), flush=True)
    rng = np.random.default_rng(0)
    # edit the smooth-union k at the root, and the root's right-hand leaf transform's child param
    for name in ("union50", "mix120"):
        node = SCENES[name]()
        cached = T.build(node, params_as_slots=True)
        folded = T.build(node)
        print(f"{name}: folded tape {len(folded)} instr / {folded.n_slots} slots; params-as-slots tape "
              f"{len(cached)} instr / {cached.n_slots} slots / {cached.n_params} params", flush=True)
        ks = iter(np.linspace(0.05, 0.2, 10_000))
        for N, label in ((10_000, "probe 10k"), (100_000, "slice 316^2")):
            p = rng.uniform(-2, 2, (N, 3))
            def new_node():
                return edit(node, (), "k", float(next(ks)))
            def np_path():
                numpy_eval.evaluate(new_node(), p)
            def rebuild(th):
                def f():
                    tp = T.build(new_node())
                    fluidform_core.Tape(tp.ops, tp.imms, tp.consts, tp.n_slots, tp.out_slot).eval(p, threads=th)
                return f
            def cache(th):
                def f():
                    nd = new_node()
                    c = T.with_params(cached, T.param_values(nd))
                    fluidform_core.Tape(cached.ops, cached.imms, c, cached.n_slots, cached.out_slot).eval(p, threads=th)
                return f
            rt_f = fluidform_core.Tape(folded.ops, folded.imms, folded.consts, folded.n_slots, folded.out_slot)
            rt_c = fluidform_core.Tape(cached.ops, cached.imms, cached.consts, cached.n_slots, cached.out_slot)
            pieces = {
                "numpy re-eval": (np_path, 5),
                "rebuild+rust 1T": (rebuild(1), 5),
                "rebuild+rust allT": (rebuild(0), 5),
                "cached: params+rust 1T": (cache(1), 20),
                "cached: params+rust allT": (cache(0), 20),
                "eval only folded 1T": (lambda: rt_f.eval(p, threads=1), 20),
                "eval only folded allT": (lambda: rt_f.eval(p, threads=0), 20),
                "eval only slots 1T": (lambda: rt_c.eval(p, threads=1), 20),
                "eval only slots allT": (lambda: rt_c.eval(p, threads=0), 20),
                "tape build only": (lambda: T.build(new_node()), 5),
                "param_values+with_params": (lambda: T.with_params(cached, T.param_values(new_node())), 50),
                "new_node (edit copy)": (new_node, 50),
            }
            res = {k: [] for k in pieces}
            for _ in range(2):   # alternate
                for k, (f, r) in pieces.items():
                    res[k].append(best(f, r))
            for k, v in res.items():
                b = min(v)
                print(f"  {name:8s} {label:12s} {k:28s} best {b[0]*1e3:8.2f} ms  median {b[1]*1e3:8.2f} ms", flush=True)
    print("load:", subprocess.check_output(["uptime"]).decode().strip())


if __name__ == "__main__":
    main()
