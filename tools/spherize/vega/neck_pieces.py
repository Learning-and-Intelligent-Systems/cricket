"""Finer collision pieces for the Vega's neck. Dexmate's pieces for the two
prongs of the torso's yoke (torso_l3 p7, p8) are blocks; the prongs are rounded
and the head tilts down between them, so on the blocks the head has 2.4 mm at
zero and steep looks collide that are clear on the visual mesh. The prongs are
cut again from the visual mesh, by convex decomposition (CoACD), each piece
then grown to contain the visual surface it stands for.

usage: neck_pieces.py VEGA_DESCRIPTION_DIR [--write] [--threshold 0.02]"""
import os, sys
import numpy as np, trimesh, coacd

d = sys.argv[1]; write = "--write" in sys.argv
thr = float(sys.argv[sys.argv.index("--threshold") + 1]) if "--threshold" in sys.argv else 0.02
Z0 = 0.4155  # the prongs: Dexmate's p7 and p8 start here (link frame, m)
orig = os.path.join(os.path.dirname(os.path.abspath(__file__)), "collision_orig")
vis = trimesh.load(os.path.join(d, "meshes/visual/torso_l3.glb"), force="mesh", process=False)
old = [trimesh.load(os.path.join(orig, f"torso_l3__p{i}.obj"), force="mesh", process=False) for i in (7, 8)]
print("visual bounds", vis.bounds.round(3).tolist())
top = vis.slice_plane([0, 0, Z0 - 0.004], [0, 0, 1])
print("prong part: faces", len(top.faces), "bounds", top.bounds.round(3).tolist())
coacd.set_log_level("error")
parts = coacd.run_coacd(coacd.Mesh(np.asarray(top.vertices), np.asarray(top.faces)), threshold=thr, preprocess_mode="on", preprocess_resolution=80, max_convex_hull=24, seed=0)
hulls = [trimesh.Trimesh(v, f).convex_hull for v, f in parts]
print("pieces", len(hulls), "vertices", [len(h.vertices) for h in hulls])
# the visual surface above Z0, each point given to the piece it is nearest; that piece grows to hold it
pts = np.vstack([top.vertices, trimesh.sample.sample_surface(top, 60000, seed=0)[0]])
pts = pts[pts[:, 2] >= Z0]
def outside(h, p):  # signed distance outside a convex hull (m), by its face planes
    return (p @ h.face_normals.T - np.einsum("ij,ij->i", h.face_normals, h.triangles[:, 0])).max(axis=1)
D = np.stack([outside(h, pts) for h in hulls], axis=1)
print("before growing: visual points outside every piece by > 0.5 mm: %d of %d, worst %.1f mm" % ((D.min(axis=1) > 5e-4).sum(), len(pts), 1000 * D.min(axis=1).max()))
own = D.argmin(axis=1)
grown = []
for k, h in enumerate(hulls):
    mine = pts[(own == k) & (D[:, k] > 0)]
    g = trimesh.Trimesh(np.vstack([h.vertices, mine])).convex_hull if len(mine) else h
    grown.append(g)
D = np.stack([outside(h, pts) for h in grown], axis=1)
print("after growing: worst %.2f mm; vertices" % (1000 * D.min(axis=1).max()), [len(g.vertices) for g in grown])
vol = lambda hs: sum(h.volume for h in hs)
print("volume: Dexmate's two blocks %.0f cm3, new pieces %.0f cm3 (sum, pieces may overlap)" % (1e6 * vol([o.convex_hull for o in old]), 1e6 * vol(grown)))
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "neck_new")
os.makedirs(out, exist_ok=True)
for f in os.listdir(out):
    os.remove(os.path.join(out, f))
for k, g in enumerate(grown):
    g.export(os.path.join(out, f"torso_l3__n{k}.obj"))
print("wrote", len(grown), "torso pieces")
# the head's three links: Dexmate's pieces are one to three hulls a link
for link in ("head_l1", "head_l2", "head_l3"):
    v = trimesh.load(os.path.join(d, f"meshes/visual/{link}.glb"), force="mesh", process=False)
    parts = coacd.run_coacd(coacd.Mesh(np.asarray(v.vertices), np.asarray(v.faces)), threshold=thr, preprocess_mode="on", preprocess_resolution=80, max_convex_hull=10, seed=0)
    hs = [trimesh.Trimesh(a, b).convex_hull for a, b in parts]
    P = np.vstack([v.vertices, trimesh.sample.sample_surface(v, 40000, seed=0)[0]])
    D = np.stack([outside(x, P) for x in hs], axis=1); own = D.argmin(axis=1); before = D.min(axis=1).max()
    hs = [trimesh.Trimesh(np.vstack([x.vertices, P[(own == k) & (D[:, k] > 0)]])).convex_hull for k, x in enumerate(hs)]
    D = np.stack([outside(x, P) for x in hs], axis=1)
    for k, x in enumerate(hs):
        x.export(os.path.join(out, f"{link}__n{k}.obj"))
    print(f"{link}: {len(hs)} pieces, vertices {[len(x.vertices) for x in hs]}, visual outside before growing {1000*before:.1f} mm, after {1000*D.min(axis=1).max():.2f} mm")
