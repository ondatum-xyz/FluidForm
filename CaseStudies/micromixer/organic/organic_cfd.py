"""OpenFOAM simulation of the mixing in the organic micromixer's channel (2D, depth-averaged), on two meshes.

The channel is 0.1 mm deep and mm wide, so the depth-averaged flow is Hele-Shaw (lubrication) flow, which is a
potential flow in the plane: `potentialFoam` gives the velocity field exactly. `scalarTransportFoam` then carries the
fraction of fluid A (1 in A's slots, 0 in B's) with the diffusivity of the mixed stream, to steady state. The inlet is
the real slot pattern: A's slot opens each pitch at one wall, B's fills the rest.

    python organic_cfd.py            # both meshes (a few minutes), writes cfd/ and organic_cfd.json
    python organic_cfd.py --plot     # the figure, from the saved fields

Not simulated: the depth profile (Taylor dispersion is negligible at this aspect ratio and Peclet number), the
junction where the slots open into the channel, and a viscosity that varies with the mixture (one mixed-stream
value is used).
"""
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from organic_model import D0, H, Spec, mix_viscosity

HERE = Path(__file__).resolve().parent
CASES = HERE / "cfd"
IMAGE = "opencfd/openfoam-default:2312"
BASHRC = "/usr/lib/openfoam/openfoam2312/etc/bashrc"
MESHES = {"coarse": dict(ny=160, nxt=120, nxs=360), "fine": dict(ny=320, nxt=240, nxs=720)}


def params():
    g = json.loads((HERE / "organic_design.json").read_text())
    spec = Spec()
    f = g["f"]
    W, Wn, Lt, Ls = (g[k] * 1e-3 for k in ("W_mix_mm", "W_narrow_mm", "L_taper_mm", "L_straight_mm"))
    lam = g["lam_mm"] * 1e-3
    q = g["Q_ul_min"] * 1e-9 / 60.0
    D = D0 * 1e-3 / mix_viscosity(spec.mu_a, spec.mu_b, f)
    return dict(f=f, W=W, Wn=Wn, Lt=Lt, Ls=Ls, lam=lam, q=q, D=D, h=H)


def a_intervals(p, layout):
    """A's slots across the channel edge, as (start, end) in metres from the -y wall.
    built: the layout in the example: 8 A, and B filling the rest with half a slot against each wall, so the pattern
           is mirror-symmetric at both walls (B's tree has nine leaves, the end two at half flow).
    prev:  the first layout: 8 A + 8 whole B slots, A's slot at the -y wall and B's at the +y wall.
    a7b8:  7 A + 8 B on one pitch, a whole B slot at each wall."""
    lam, f, W = p["lam"], p["f"], p["W"]
    if layout == "prev":
        return [(k * lam, k * lam + f * lam) for k in range(8)]
    if layout == "built":
        s = (1.0 - f) * lam / 2.0
        return [(s + k * lam, s + k * lam + f * lam) for k in range(8)]
    if layout == "a7b8":
        wa, wb = f * W / 7.0, (1.0 - f) * W / 8.0
        return [(wb + k * (wa + wb), wb + k * (wa + wb) + wa) for k in range(7)]
    raise ValueError(layout)


def inlet_profile(p, ny, layout="built"):
    """Fraction of A in each inlet cell (j = 0 at the -y wall), integrated exactly over the cell, so the inlet's A
    fraction is exactly f on any mesh."""
    edges = np.linspace(0.0, p["W"], ny + 1)
    out = np.zeros(ny)
    for a0, a1 in a_intervals(p, layout):
        out += np.clip(np.minimum(edges[1:], a1) - np.maximum(edges[:-1], a0), 0.0, None)
    return out / (edges[1:] - edges[:-1])


def write_case(name, ny, nxt, nxs, layout="built"):
    p = params()
    d = CASES / name
    for sub in ("0", "constant", "system"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    W, Wn, Lt, L = p["W"], p["Wn"], p["Lt"], p["Lt"] + p["Ls"]
    h = p["h"] / 2.0
    uin = p["q"] / (W * p["h"])
    hdr = lambda cls, obj: ("FoamFile\n{ version 2.0; format ascii; class %s; object %s; }\n" % (cls, obj))
    v = [(0, -W / 2), (Lt, -Wn / 2), (Lt, Wn / 2), (0, W / 2), (L, -Wn / 2), (L, Wn / 2)]
    verts = [(x, y, -h) for x, y in v] + [(x, y, h) for x, y in v]
    vs = "\n".join("    (%.9g %.9g %.9g)" % t for t in verts)
    # vertices 0..5 at -z, 6..11 at +z ; 0 1 2 3 = taper start/end, 4 5 = outlet
    (d / "system" / "blockMeshDict").write_text(hdr("dictionary", "blockMeshDict") + f"""convertToMeters 1;
vertices
(
{vs}
);
blocks
(
    hex (0 1 2 3 6 7 8 9) ({nxt} {ny} 1) simpleGrading (1 1 1)
    hex (1 4 5 2 7 10 11 8) ({nxs} {ny} 1) simpleGrading (1 1 1)
);
edges ();
boundary
(
    inlet {{ type patch; faces ((0 6 9 3)); }}
    outlet {{ type patch; faces ((4 5 11 10)); }}
    walls {{ type wall; faces ((0 1 7 6) (1 4 10 7) (3 9 8 2) (2 8 11 5)); }}
    frontAndBack {{ type empty; faces ((0 3 2 1) (6 7 8 9) (1 2 5 4) (7 10 11 8)); }}
);
""")
    (d / "0" / "U").write_text(hdr("volVectorField", "U") + f"""dimensions [0 1 -1 0 0 0 0];
internalField uniform ({uin:.9g} 0 0);
boundaryField
{{
    inlet {{ type fixedValue; value uniform ({uin:.9g} 0 0); }}
    outlet {{ type zeroGradient; }}
    walls {{ type noSlip; }}
    frontAndBack {{ type empty; }}
}}
""")
    (d / "0" / "p").write_text(hdr("volScalarField", "p") + """dimensions [0 2 -2 0 0 0 0];
internalField uniform 0;
boundaryField
{
    inlet { type zeroGradient; }
    outlet { type fixedValue; value uniform 0; }
    walls { type zeroGradient; }
    frontAndBack { type empty; }
}
""")
    prof = inlet_profile(p, ny, layout)
    vals = "\n".join("%g" % x for x in prof)
    (d / "0" / "T").write_text(hdr("volScalarField", "T") + f"""dimensions [0 0 0 0 0 0 0];
internalField uniform {p['f']:.6g};
boundaryField
{{
    inlet {{ type fixedValue; value nonuniform List<scalar> {ny}
(
{vals}
); }}
    outlet {{ type zeroGradient; }}
    walls {{ type zeroGradient; }}
    frontAndBack {{ type empty; }}
}}
""")
    (d / "constant" / "transportProperties").write_text(hdr("dictionary", "transportProperties") +
                                                       f"DT DT [0 2 -1 0 0 0 0] {p['D']:.6g};\n")
    (d / "system" / "controlDict").write_text(hdr("dictionary", "controlDict") + """application scalarTransportFoam;
startFrom startTime; startTime 0; stopAt endTime; endTime 10; deltaT 0.01;
writeControl runTime; writeInterval 10; writeFormat ascii; writePrecision 8; timeFormat general; timePrecision 6;
runTimeModifiable no;
""")
    (d / "system" / "fvSchemes").write_text(hdr("dictionary", "fvSchemes") + """ddtSchemes { default Euler; }
gradSchemes { default Gauss linear; }
divSchemes { default none; div(phi,T) Gauss limitedLinear 1; div(phi,U) Gauss linear; }
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
""")
    (d / "system" / "fvSolution").write_text(hdr("dictionary", "fvSolution") + """solvers
{
    Phi { solver PCG; preconditioner DIC; tolerance 1e-12; relTol 0; }
    p { solver PCG; preconditioner DIC; tolerance 1e-12; relTol 0; }
    T { solver PBiCGStab; preconditioner DILU; tolerance 1e-10; relTol 0; }
}
potentialFlow { nNonOrthogonalCorrectors 3; }
SIMPLE { nNonOrthogonalCorrectors 0; }
PISO { nCorrectors 2; nNonOrthogonalCorrectors 0; }
""")
    return d


def run_case(d):
    (d / "run.sh").write_text(f"#!/bin/bash\nsource {BASHRC}\ncd /case\nblockMesh > log.blockMesh 2>&1 || exit 1\n"
                              "checkMesh > log.checkMesh 2>&1\npotentialFoam -writePhi > log.potentialFoam 2>&1 || exit 1\n"
                              "scalarTransportFoam > log.scalarTransport 2>&1\n")
    subprocess.run(["docker", "run", "--rm", "--entrypoint", "bash", "-v", f"{d}:/case", IMAGE, "/case/run.sh"], check=True)


def read_list(path, kind):
    txt = Path(path).read_text()
    m = re.search(r"internalField\s+nonuniform\s+List<\w+>\s*\n?(\d+)\s*\n?\(", txt)
    n = int(m.group(1))
    body = txt[m.end():]
    body = body[:body.index("\n)\n")]
    if kind == "s":
        return np.array(body.split(), float)[:n]
    return np.array(re.findall(r"\(([^)]*)\)", body)[:n] and [list(map(float, s.split())) for s in re.findall(r"\(([^)]*)\)", body)])[:n]


def last_time(d):
    ts = [float(x.name) for x in d.iterdir() if re.fullmatch(r"[0-9.]+", x.name) and x.name != "0"]
    return str(int(max(ts))) if max(ts) == int(max(ts)) else str(max(ts))


def collect(name, ny, nxt, nxs, layout="built"):
    p = params()
    d = CASES / name
    t = last_time(d)
    T = read_list(d / t / "T", "s")
    U = read_list(d / t / "U", "v")
    n1 = nxt * ny
    T1, T2 = T[:n1].reshape(ny, nxt), T[n1:].reshape(ny, nxs)
    U1, U2 = U[:n1, 0].reshape(ny, nxt), U[n1:, 0].reshape(ny, nxs)
    c = np.concatenate([T1, T2], axis=1)           # [y index, x index]
    u = np.concatenate([U1, U2], axis=1)
    x = np.concatenate([(np.arange(nxt) + 0.5) / nxt * p["Lt"], p["Lt"] + (np.arange(nxs) + 0.5) / nxs * p["Ls"]])
    prof = inlet_profile(p, ny, layout)
    fbar = p["f"]
    s0 = math.sqrt(np.mean((prof - prof.mean()) ** 2))
    w = np.abs(u) + 1e-12
    mean = (c * w).sum(0) / w.sum(0)
    var = ((c - mean) ** 2 * w).sum(0) / w.sum(0)
    mix = 1.0 - np.sqrt(var) / s0
    return dict(x=x, c=c, mix=mix, mean=mean, s0=s0, time=t)


def analytic(x):
    """The design model's mixing index along the channel (the stripe Fourier series with the taper's equivalent time)."""
    from organic_model import Design, intensity
    g = json.loads((HERE / "organic_design.json").read_text())
    d = Design(Spec(), g["K"], g["lam_mm"] * 1e-3, g["a_diam_mm"] and np.asarray(g["a_diam_mm"]) * 1e-3,
               np.asarray(g["b_diam_mm"]) * 1e-3, g["W_narrow_mm"] * 1e-3, g["L_taper_mm"] * 1e-3, g["L_straight_mm"] * 1e-3)
    qa, qb, q = d.flows()
    f = qa / q
    D = D0 * 1e-3 / mix_viscosity(d.spec.mu_a, d.spec.mu_b, f)
    out = []
    for xi in x:
        t = d.W_mix ** 2 * H * d.mix_integral(xi) / q
        out.append(1.0 - intensity(f, d.lam, D, t))
    return np.array(out)


RUNS = [("built_coarse", "built", "coarse"), ("built_fine", "built", "fine"), ("prev_fine", "prev", "fine"),
        ("a7b8_fine", "a7b8", "fine")]


def main():
    out = {}
    res = {}
    for name, layout, mesh in RUNS:
        m = MESHES[mesh]
        d = write_case(name, layout=layout, **m)
        print("running", name, flush=True)
        run_case(d)
        r = collect(name, layout=layout, **m)
        res[name] = r
        np.savez_compressed(d / "fields.npz", x=r["x"], c=r["c"], mix=r["mix"])
        out[name] = dict(layout=layout, mesh=mesh, cells=m["ny"] * (m["nxt"] + m["nxs"]), mix_exit=float(r["mix"][-1]),
                         mix_at_mm={str(k): float(np.interp(k * 1e-3, r["x"], r["mix"])) for k in (1, 2, 4, 6, 8)})
    xe = res["built_fine"]["x"]
    out["design_model_exit"] = float(analytic([xe[-1]])[0])
    out["built_fine_vs_coarse_exit_diff"] = float(abs(res["built_fine"]["mix"][-1] - res["built_coarse"]["mix"][-1]))
    json.dump(out, open(HERE / "organic_cfd.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


def figure(path):
    """The mixing as built, three ways: the stripes along the channel (unrolled to its own width, so they stay
    visible after the taper), cross-sections at four stations, and the mixing index for each layout against the
    design model."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    p = params()
    f = {n: np.load(CASES / n / "fields.npz") for n, _, _ in RUNS}
    r = f["built_fine"]
    x, c = r["x"] * 1e3, r["c"]
    L, Lt = (p["Lt"] + p["Ls"]) * 1e3, p["Lt"] * 1e3
    fa = p["f"]
    # site palette (dark): ground and ink; the fluids keep their render colours, B blue and A orange, and fully mixed
    # is the mixed channel's violet (the same scale colours the end-to-end render)
    ground, ink, ink2, hair = "#08090b", "#ecedef", "#8a8f98", "#2c2c2a"
    blue, orange, violet = "#2a62eb", "#eb6114", "#8c52d9"
    cmap = LinearSegmentedColormap.from_list("ab", [blue, violet, orange])
    norm = TwoSlopeNorm(vmin=0.0, vcenter=fa, vmax=1.0)
    lines = {"built_fine": ("#199e70", 2.4, "-", "as built: half a B slot at each wall", 0),
             "prev_fine": ("#9085e9", 1.6, "-", "first layout: A slot at one wall, B at the other", 7),
             "a7b8_fine": ("#c98500", 1.6, (0, (4, 2)), "7 A + 8 B: a whole B slot at each wall", -7)}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": ink, "axes.labelcolor": ink2,
                         "xtick.color": ink2, "ytick.color": ink2, "axes.edgecolor": hair})
    fig = plt.figure(figsize=(12, 9.6), facecolor=ground)

    def style(ax):
        ax.set_facecolor(ground)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(hair)

    # 1. the stripes, unrolled: across = position from wall to wall, whatever the channel's width there
    ax = fig.add_axes([0.07, 0.66, 0.74, 0.24])
    ax.imshow(c, extent=[0, L, 0, 1], origin="lower", aspect="auto", cmap=cmap, norm=norm, interpolation="bilinear")
    ax.axvline(Lt, color=ink, lw=0.8, ls=(0, (2, 3)), alpha=0.6)
    ax.text(Lt + 0.06, 1.012, "taper ends: 2.5 mm → 0.26 mm wide", color=ink2, fontsize=8.5, va="bottom",
            transform=ax.get_xaxis_transform())
    ax.set_xlim(0, L); ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(["wall", "centre", "wall"])
    ax.set_xlabel("distance along the channel, mm", labelpad=2)
    ax.set_title("Fraction of fluid A along the channel, as built (OpenFOAM, steady, 307k cells)\n"
                 "unrolled: each column spans the channel from wall to wall at that point", loc="left", fontsize=10.5,
                 color=ink, pad=24)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cax = fig.add_axes([0.83, 0.66, 0.014, 0.24])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, ticks=[0, fa, 1])
    cb.ax.set_yticklabels(["0  pure B", f"{fa:.2f}  fully mixed", "1  pure A"], fontsize=8.5, color=ink2)
    cb.outline.set_visible(False)

    # 2. cross-sections at four stations
    stations = [0.25, Lt, 4.0, L - 0.01]
    names = ["0.25 mm: stripes", "%.1f mm: end of taper" % Lt, "4 mm", "8 mm: exit"]
    eta = (np.arange(c.shape[0]) + 0.5) / c.shape[0]
    w = 0.76 / 4
    for k, (xs, nm) in enumerate(zip(stations, names)):
        a2 = fig.add_axes([0.07 + k * w + 0.01, 0.38, w - 0.035, 0.18])
        style(a2)
        j = int(np.argmin(np.abs(x - xs)))
        a2.axhline(fa, color=ink2, lw=0.8, ls=(0, (2, 3)))
        a2.fill_between(eta, fa, c[:, j], color=ink2, alpha=0.12, lw=0)
        a2.plot(eta, c[:, j], color=ink, lw=1.4)
        a2.set_ylim(-0.03, 1.03); a2.set_xlim(0, 1)
        a2.set_xticks([0, 1]); a2.set_xticklabels(["wall", "wall"], fontsize=8)
        a2.set_title(nm, loc="left", fontsize=9, color=ink, pad=4)
        if k == 0:
            a2.set_ylabel("fraction of A")
        else:
            a2.set_yticklabels([])
        if k == 3:
            a2.text(0.98, fa + 0.05, "fully mixed (%.2f)" % fa, color=ink2, fontsize=7.5, ha="right", va="bottom")

    # 3. mixing index along the channel, each layout against the model
    a3 = fig.add_axes([0.07, 0.07, 0.74, 0.22])
    style(a3)
    a3.axvspan(0, Lt, color=ink2, alpha=0.06, lw=0)
    a3.text(Lt / 2, 0.04, "taper", color=ink2, fontsize=8.5, ha="center")
    a3.axhline(0.99, color=ink2, lw=0.8, ls=(0, (2, 3)))
    a3.text(0.05, 0.995, "99 % target", color=ink2, fontsize=8.5, va="bottom")
    a3.plot(x, analytic(r["x"]), color=ink, lw=1.2, ls=(0, (5, 3)), label="design model (periodic stripes)")
    for n, (col, lw, ls, lab, dy) in lines.items():
        m = f[n]["mix"]
        a3.plot(x, m, color=col, lw=lw, ls=ls, label=lab)
        a3.plot([x[-1] + 0.05, x[-1] + 0.22], [m[-1]] * 2, color=col, lw=lw, ls="-", clip_on=False)
        a3.annotate("%.1f %%" % (100 * m[-1]), (x[-1] + 0.22, m[-1]), xytext=(4, dy), textcoords="offset points", annotation_clip=False,
                    color=ink, fontsize=9, va="center")
    a3.set_xlim(0, L); a3.set_ylim(0, 1.03)
    a3.set_xlabel("distance along the channel, mm"); a3.set_ylabel("mixing index")
    a3.set_title("Mixing index (1 = fully mixed), flux-weighted across the channel", loc="left", fontsize=10.5,
                 color=ink, pad=8)
    a3.legend(loc="lower right", bbox_to_anchor=(1.0, 0.08), frameon=False, fontsize=8.5, labelcolor=ink)
    fig.savefig(path, dpi=160, facecolor=ground)


if __name__ == "__main__":
    if "--plot" in sys.argv:
        figure(HERE.parent / "images" / "organic_cfd.png")
    else:
        main()
