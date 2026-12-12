import numpy as np, zlib, time, sys, os
import fluidform_mesh as fm
from fluidform import marching_cubes as mc
OUT = "/private/tmp/claude-501/s/935745381185/scratchpad/out"
os.system("uptime")
for c in sys.argv[1:]:
    d = np.load(f"{OUT}/py_{c}.npz"); v, f = d["v"], d["f"]
    vz = np.c_[v[:, 0], -v[:, 2], v[:, 1]]
    xv, xf = fm.threemf_mesh_xml(vz, f.astype(np.int64)); data = xv + xf
    for lvl in (6, 1):
        t0, c0 = time.perf_counter(), time.process_time(); z, crc = fm.par_deflate(data, lvl); t = [time.perf_counter()-t0, time.process_time()-c0]
        ok = zlib.decompress(z, -15) == data and crc == zlib.crc32(data)
        print(c, f"level{lvl}", "par_deflate wall/cpu", [round(x, 3) for x in t], "MB", round(len(z)/1e6, 1), "roundtrip_ok", ok, flush=True)
