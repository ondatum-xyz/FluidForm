import numpy as np
def ang(a, b):
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-30)
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-30)
    return np.degrees(np.arccos(np.clip((a * b).sum(1), -1, 1)))
def gradient(g, p, tap):
    out = np.empty((len(p), 3))
    for a in range(3):
        d = np.zeros(3); d[a] = tap
        out[:, a] = (g(p + d) - g(p - d)) / (2 * tap)
    return out
def astats(x):
    return {"n": int(len(x)), "mean_deg": float(x.mean()), "p50_deg": float(np.percentile(x, 50)),
            "p95_deg": float(np.percentile(x, 95)), "p99_deg": float(np.percentile(x, 99)), "max_deg": float(x.max())}
