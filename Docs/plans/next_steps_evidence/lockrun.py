"""Run a command while holding a machine-wide lock, so timed runs from
different measurement agents never overlap. Records load average before
and after. Usage: python lockrun.py <logfile> <cmd> [args...]"""
import fcntl, os, subprocess, sys, time

LOCK = os.environ.get("FF_BENCH_LOCK", "/private/tmp/ff_next_steps_bench.lock")
log, cmd = sys.argv[1], sys.argv[2:]
with open(LOCK, "w") as fh:
    t_wait = time.time()
    fcntl.flock(fh, fcntl.LOCK_EX)
    waited = time.time() - t_wait
    l0 = os.getloadavg()
    t0 = time.time()
    with open(log, "a") as out:
        out.write(f"\n### {time.strftime('%Y-%m-%d %H:%M:%S')} cmd={' '.join(cmd)}\n"
                  f"### waited_for_lock={waited:.1f}s load_before={l0}\n")
        out.flush()
        rc = subprocess.call(cmd, stdout=out, stderr=subprocess.STDOUT)
        out.write(f"### rc={rc} wall={time.time()-t0:.2f}s load_after={os.getloadavg()}\n")
sys.exit(rc)
