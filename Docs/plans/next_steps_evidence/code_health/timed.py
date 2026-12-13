"""Run a command with a hard timeout (kills its process group), from a working folder, and print
rc / wall seconds and the last lines of output. Usage: python timed.py <seconds> <cwd> <cmd...>"""
import os, signal, subprocess, sys, time
limit, cwd, cmd = float(sys.argv[1]), sys.argv[2], sys.argv[3:]
t0 = time.time()
p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
try:
    out, _ = p.communicate(timeout=limit); rc = p.returncode
except subprocess.TimeoutExpired:
    os.killpg(p.pid, signal.SIGKILL); out, _ = p.communicate(); rc = "TIMEOUT"
lines = out.decode(errors="replace").splitlines()
print("\n".join(l[:300] for l in lines[-25:]))
print(f"@@ rc={rc} wall={time.time()-t0:.1f}s limit={limit:.0f}s lines={len(lines)}")
