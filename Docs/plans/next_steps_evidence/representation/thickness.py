"""Local wall thickness of the thin cases: from true surface points, the distance inward along the normal to the opposite face."""
import numpy as np, rep_lib as R
rng = np.random.default_rng(7)
for name, c in R.cases({"gyroid", "hxwall", "hx"}).items():
    p = R.true_surface_points(c, 30000, 1.0, rng, band=0.2)
    g = c.grad64(p); n = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
    s = np.linspace(0.01, 4.0, 400)
    v = c.gpu((p[:, None, :] - s[None, :, None] * n[:, None, :]).reshape(-1, 3)).reshape(len(p), -1)
    out = v > 0
    t = np.where(out.any(1), s[out.argmax(1)], np.inf)
    q = lambda x: float(np.percentile(t, x))
    R.emit("b_thickness", case=name, n=len(p), p1_mm=q(1), p5_mm=q(5), p25_mm=q(25), p50_mm=q(50), p75_mm=q(75),
           frac_under_0p3=float((t < 0.3).mean()), frac_under_0p65=float((t < 0.65).mean()), frac_under_1p3=float((t < 1.3).mean()),
           frac_over_4=float(np.isinf(t).mean()))
