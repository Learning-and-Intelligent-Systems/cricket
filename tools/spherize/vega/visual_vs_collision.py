"""How much of each link's VISUAL geometry lies outside its collision pieces
(Dexmate vega_1p_gripper.urdf). usage: visual_vs_collision.py URDF"""
import os, sys
import numpy as np, trimesh
from lxml import etree

def T_of(e):
    o = e.find("origin")
    xyz = [float(v) for v in ((o.get("xyz") if o is not None else None) or "0 0 0").split()]
    rpy = [float(v) for v in ((o.get("rpy") if o is not None else None) or "0 0 0").split()]
    T = trimesh.transformations.euler_matrix(*rpy, axes="sxyz"); T[:3, 3] = xyz
    return T

u = sys.argv[1]; d = os.path.dirname(u)
for l in etree.parse(u).getroot().findall("link"):
    V = []
    for v in l.findall("visual"):
        m = trimesh.load(os.path.join(d, v.find("geometry/mesh").get("filename")), force="mesh", process=False)
        m.apply_transform(T_of(v)); V.append(m)
    if not V: continue
    vis = trimesh.util.concatenate(V)
    pts = np.vstack([vis.vertices, trimesh.sample.sample_surface(vis, 20000, seed=0)[0]])
    cols = []
    for c in l.findall("collision"):
        m = trimesh.load(os.path.join(d, c.find("geometry/mesh").get("filename")), force="mesh", process=False)
        m.apply_transform(T_of(c)); cols += [p.convex_hull for p in m.split(only_watertight=False)]
    ext = np.round(vis.extents * 1000).astype(int)
    if not cols:
        print(f"{l.get('name'):16s} NO COLLISION; visual extents mm {ext}"); continue
    out = np.full(len(pts), np.inf)
    for h in cols:
        sd = trimesh.proximity.signed_distance(h, pts)  # + inside
        out = np.minimum(out, -sd)
    print(f"{l.get('name'):16s} pieces {len(cols):2d} | visual outside collision: max {max(out.max(),0)*1000:5.1f} mm, share >2 mm {100*(out>0.002).mean():4.1f}% | visual extents {ext}")
