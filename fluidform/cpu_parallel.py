"""Evaluate SDFs on the CPU over a small thread pool.

NumPy's ufuncs release the GIL, so evaluating a large point set as 256k-point
chunks on a few threads runs 1.5-1.8x faster than one call, with lower peak
memory (each chunk's temporaries are a quarter of a 1M-point call's), and the
result is bitwise identical: every IR rule is per point, so where the input is
split changes nothing. Past four workers memory bandwidth, not the GIL, is the
limit, and more threads or bigger chunks are slower
(Docs/plans/rust_feasibility.md, section 2.9).

``map_rows(fn, points)`` is the one entry point: it splits ``points`` into
chunks, runs ``fn`` on each in the module's pool and joins the results in
order. It runs ``fn`` in the calling thread instead (in 1M-point chunks, as
before threading) when the input is small, when there is one worker, when
``threaded=False``, or when it is called from one of the pool's own threads
(so nested calls can't deadlock the pool).

User code is not threaded unless it says it may be: a tree holding an
``ir.Custom`` node (a ``CustomSDF``'s ``sdf_numpy``) runs in the calling
thread unless the node's function, or the object it is a method of, has
``THREAD_SAFE = True`` (see :func:`thread_safe`). Library formulas are pure
NumPy on read-only arrays and are always threaded.

Workers: ``min(4, os.cpu_count())`` by default; the ``FLUIDFORM_CPU_THREADS``
environment variable or :func:`set_workers` changes it (1 turns threading off).
"""
from __future__ import annotations

import contextvars
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

CHUNK = 1 << 18          # points per threaded chunk (256k: the spike's best at 4 workers)
SERIAL_CHUNK = 1 << 20   # points per chunk when not threading: bounds NumPy's temporaries, as before
MIN_POINTS = 2 * CHUNK   # below this many points one call in the calling thread is faster

_lock = threading.Lock()
_pool = None             # (workers, ThreadPoolExecutor)
_workers = None          # None: from the environment, else min(4, cpu_count)
_local = threading.local()


def _default_workers() -> int:
    env = os.environ.get("FLUIDFORM_CPU_THREADS", "").strip()
    if env:
        try:
            return max(1, int(env))
        except ValueError:
            pass
    return max(1, min(4, os.cpu_count() or 1))


def workers() -> int:
    """How many threads :func:`map_rows` uses."""
    return _workers if _workers is not None else _default_workers()


def set_workers(n=None) -> None:
    """Use ``n`` threads for CPU evaluation (1: none; None: the default,
    ``FLUIDFORM_CPU_THREADS`` or ``min(4, os.cpu_count())``). Calls already
    running finish on the old pool, whose threads exit once it is unused."""
    global _workers
    if n is not None:
        n = int(n)
        if n < 1:
            raise ValueError(f"workers must be at least 1, got {n}")
    with _lock:
        _workers = n


def _mark_worker():
    _local.in_pool = True


def _get_pool(n):
    # A pool of another size is dropped, not shut down: a call in another thread may
    # still be submitting to it. Its idle threads exit when it is garbage-collected.
    global _pool
    with _lock:
        if _pool is None or _pool[0] != n:
            _pool = (n, ThreadPoolExecutor(max_workers=n, thread_name_prefix="fluidform-cpu",
                                           initializer=_mark_worker))
        return _pool[1]


def _reset_after_fork():
    # A forked child has the pool object but none of its threads.
    global _pool, _lock
    _pool = None
    _lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_after_fork)


def thread_safe(trees) -> bool:
    """Whether the IR trees may be evaluated from several threads at once: true
    unless one holds an ``ir.Custom`` whose function (or, for a bound method such
    as ``CustomSDF.sdf_numpy``, its object) lacks ``THREAD_SAFE = True``. User
    NumPy code may keep state between calls (a cache, a counter, a lazily built
    table) that threads would race on, so it opts in rather than out."""
    from .ir import nodes as n
    for tree in trees:
        for node in n.walk(tree):
            if isinstance(node, n.Custom):
                fn = node.fn
                owner = getattr(fn, "__self__", None)
                if not (getattr(fn, "THREAD_SAFE", False) or getattr(owner, "THREAD_SAFE", False)):
                    return False
    return True


class _Out:
    """The joined result, filled chunk by chunk (no list of parts and copy at the end)."""

    def __init__(self, total):
        self.total, self.arrays, self.tuple = total, None, False

    def put(self, start, part):
        if self.arrays is None:
            self.tuple = isinstance(part, tuple)
            parts = part if self.tuple else (part,)
            self.arrays = [np.empty((self.total,) + np.shape(a)[1:], np.asarray(a).dtype) for a in parts]
        for out, a in zip(self.arrays, part if self.tuple else (part,)):
            out[start:start + len(a)] = a

    def result(self):
        return tuple(self.arrays) if self.tuple else self.arrays[0]


def map_rows(fn, points, threaded=True, chunk=None, serial_chunk=None):
    """``fn(points)`` computed chunk by chunk: ``fn`` takes rows of ``points`` and
    returns one array, or a tuple of arrays, with a row per input row; the chunks'
    results are joined in order. With ``threaded`` (and enough points, more than
    one worker, and not already on a pool thread) the chunks (``chunk`` points,
    default ``CHUNK``) run on the thread pool; otherwise in this thread, in
    ``serial_chunk``-point chunks (default ``SERIAL_CHUNK``). The first
    exception raised by a chunk is raised here, after the chunks not yet
    started are cancelled."""
    total = len(points)
    w = workers()
    if not threaded or w < 2 or total < MIN_POINTS or getattr(_local, "in_pool", False):
        step = int(serial_chunk or SERIAL_CHUNK)
        if total <= step:
            return fn(points)
        out = _Out(total)
        for s in range(0, total, step):
            out.put(s, fn(points[s:s + step]))
        return out.result()
    size = int(chunk or CHUNK)
    pool = _get_pool(w)
    starts = range(0, total, size)
    # Each chunk runs in a copy of the caller's context (context variables apply on the
    # pool threads as they would inline) under the caller's np.errstate, passed
    # explicitly: NumPy before 2 keeps it per thread, not in a context variable.
    err = np.geterr()

    def run(q):
        with np.errstate(**err):
            return fn(q)

    futures = [pool.submit(contextvars.copy_context().run, run, points[s:s + size]) for s in starts]
    out = _Out(total)
    try:
        for k, s in enumerate(starts):
            out.put(s, futures[k].result())
            futures[k] = None                    # drop the part: it is in the output now
    except BaseException:
        for f in futures:
            if f is not None:
                f.cancel()
        raise
    return out.result()


def evaluate(tree, points, threaded=None) -> np.ndarray:
    """``ir.numpy_eval.evaluate(tree, points)`` on the thread pool: the same
    float64 distances, bitwise. ``threaded`` None: unless the tree holds user
    code that hasn't opted in (:func:`thread_safe`)."""
    from .ir import numpy_eval
    p = np.asarray(points, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3:
        return numpy_eval.evaluate(tree, p)          # its error
    if threaded is None:
        threaded = thread_safe((tree,))
    return map_rows(lambda q: numpy_eval.evaluate(tree, q), p, threaded)
