"""One neck link's collision pieces cut again from its visual mesh (CoACD),
each piece grown to hold the visual surface nearest it, so the pieces contain
the visual mesh. For torso_l3 only the part above Z0 (the yoke: Dexmate's
blocks p5-p8) is cut; its other pieces stay.

usage: neck_cut.py VEGA_DESCRIPTION_DIR LINK OUT_DIR THRESHOLD MAX_PIECES"""
import os, sys
import numpy as np, trimesh, coacd

d, link, out, thr, mx = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), int(sys.argv[5])
Z0 = 0.384
v = trimesh.load(os.path.join(d, f"meshes/visual/{link}.glb"), force="mesh", process=False)
if link == "torso_l3":
    v = v.slice_plane([0, 0, Z0 - 0.004], [0, 0, 1])
coacd.set_log_level("error")
parts = coacd.run_coacd(coacd.Mesh(np.asarray(v.vertices), np.asarray(v.faces)), threshold=thr, preprocess_mode="on", preprocess_resolution=100, max_convex_hull=mx, seed=0)
hs = [trimesh.Trimesh(a, b).convex_hull for a, b in parts]
P = np.vstack([v.vertices, trimesh.sample.sample_surface(v, 60000, seed=0)[0]])
if link == "torso_l3":
    P = P[P[:, 2] >= Z0]
def outside(h, p):
    return (p @ h.face_normals.T - np.einsum("ij,ij->i", h.face_normals, h.triangles[:, 0])).max(axis=1)
D = np.stack([outside(x, P) for x in hs], axis=1); own = D.argmin(axis=1); before = D.min(axis=1).max()
hs = [trimesh.Trimesh(np.vstack([x.vertices, P[(own == k) & (D[:, k] > 0)]])).convex_hull for k, x in enumerate(hs)]
D = np.stack([outside(x, P) for x in hs], axis=1)
os.makedirs(out, exist_ok=True)
for k, x in enumerate(hs):
    x.export(os.path.join(out, f"{link}__n{k}.obj"))
print(f"{link}: {len(hs)} pieces, vertices {sorted(len(x.vertices) for x in hs)[-5:]} (largest five), visual outside before growing {1000*before:.1f} mm, after {1000*D.min(axis=1).max():.2f} mm, volume {1e6*sum(x.volume for x in hs):.0f} cm3", flush=True)
