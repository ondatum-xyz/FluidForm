import math, numpy as np
from fluidform.ir import nodes as n

def quat(axis, ang):
    a = np.asarray(axis, float); a = a / np.linalg.norm(a)
    s = math.sin(ang / 2)
    return (a[0]*s, a[1]*s, a[2]*s, math.cos(ang / 2))

def sphere():
    return n.Sphere(1.0)

PRIMS = [lambda r: n.Sphere(r.uniform(.2,.5)),
         lambda r: n.Box(tuple(r.uniform(.1,.4,3))),
         lambda r: n.Torus(r.uniform(.25,.4), r.uniform(.05,.1)),
         lambda r: n.Cylinder(r.uniform(.1,.3), r.uniform(.3,.8)),
         lambda r: n.RoundedBox(tuple(r.uniform(.2,.4,3)), .05),
         lambda r: n.Ellipsoid(tuple(r.uniform(.1,.4,3))),
         lambda r: n.Pipe(r.uniform(.3,.6), r.uniform(.2,.3), .05),
         lambda r: n.Link(.2, .15, .05),
         lambda r: n.RoundedCylinder(.3, .05, .5),
         lambda r: n.TriangularPrism(.4, .5)]

def union50(seed=0, count=50, kinds=4):
    r = np.random.default_rng(seed)
    acc = None
    for i in range(count):
        prim = PRIMS[i % kinds](r).at(tuple(r.uniform(-1.5,1.5,3)), quat(r.normal(size=3), r.uniform(0, math.pi)))
        acc = prim if acc is None else n.Union(acc, prim, 0.1)
    return acc

def mix(seed=1):
    """Biggest mix of converted nodes: 120 transformed primitives of every converted kind,
    smooth unions of groups, with subtractions/intersections and the trig-heavy leaves."""
    r = np.random.default_rng(seed)
    extra = PRIMS + [lambda r: n.Helix(.3, .8, .2, .04),
                     lambda r: n.SolidAngle(.4, .6),
                     lambda r: n.CutHollowSphere(.4, .2, .03),
                     lambda r: n.DeathStar(.4, .3, .35),
                     lambda r: n.Vesica(.4, .25)]
    groups = []
    for g in range(8):
        acc = None
        for i in range(15):
            prim = extra[(g * 15 + i) % len(extra)](r).at(tuple(r.uniform(-1.5,1.5,3)), quat(r.normal(size=3), r.uniform(0, math.pi)))
            if acc is None: acc = prim
            elif i % 5 == 4: acc = n.Subtract(acc, prim, 0.05)
            elif i % 7 == 6: acc = n.Intersect(acc, n.Sphere(2.0), 0.0)
            else: acc = n.Union(acc, prim, 0.08 if i % 2 else 0.0)
        groups.append(acc.at(tuple(r.uniform(-.3,.3,3)), quat(r.normal(size=3), r.uniform(0, 1))))
    acc = groups[0]
    for g in groups[1:]:
        acc = n.Union(acc, g, 0.1)
    return acc

SCENES = {"sphere": sphere, "union50": union50, "mix120": mix}
