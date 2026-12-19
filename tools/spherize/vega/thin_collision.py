"""Thin the Vega master's collision pieces: each convex piece becomes a convex
polytope that CONTAINS it, at most a tolerance outside it, with far fewer
vertices. Every exact checker walks a piece's vertices in each distance test
(the planner's GJK, Coal in kinsim), so the cost of a test follows the count.

    thin_collision.py COLLISION_DIR [--write] [--orig DIR] [--scale 0.004] [--lo 0.002] [--hi 0.003]

The tolerance of a piece is SCALE times its bounding diagonal, kept within
[LO, HI] metres: 2 mm on an arm link, just under 3 mm on the base. (2 mm is
what the planner already allows its own simplifier on these links.) Without
--write it only prints the table. With it each .obj is replaced (the vendor's
file is kept under ORIG, by default orig/ beside it, the first time, and
every later run thins from that copy).

How: the polytope is an intersection of supporting half-spaces of the piece's
own hull, so it contains the hull by construction. It starts from 26 fixed
directions and adds, for its corner farthest outside the hull, the hull face
that corner violates most, until no corner is farther out than the tolerance.
The result is checked: every vertex of the piece inside, and the exact
distance of every corner to the hull.
"""
import os
import shutil
import sys

import numpy as np
import trimesh
from scipy.spatial import ConvexHull, HalfspaceIntersection


def _basis():
    d = np.array(
        [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
        + [(a, b, c) for a in (1, -1) for b in (1, -1) for c in (1, -1)]
        + [(1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1), (0, 1, 1), (0, 1, -1)],
        dtype=float,
    )
    d = np.vstack([d, -d])
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def _corners(dirs, offsets, interior):
    hs = np.hstack([dirs, -offsets[:, None]])
    pts = HalfspaceIntersection(hs, interior).intersections
    return pts[ConvexHull(pts).vertices]


def outer_polytope(vertices, tol, max_rounds=400, per_round=6):
    """Corner points of a polytope containing ``vertices``' hull, no corner
    more than ``tol`` outside it (by the hull's face planes)."""
    hull = ConvexHull(vertices)
    pts = vertices[hull.vertices]
    eq = np.unique(np.round(hull.equations, 9), axis=0)
    normals, d = eq[:, :3], eq[:, 3]
    interior = pts.mean(axis=0)
    dirs = _basis()
    for _ in range(max_rounds):
        corners = _corners(dirs, (pts @ dirs.T).max(axis=0), interior)
        viol = corners @ normals.T + d  # (corner, face): how far outside that face
        worst_face = viol.argmax(axis=1)
        worst = viol.max(axis=1)
        if worst.max() <= tol:
            return corners
        added = []
        for c in np.argsort(-worst)[: 4 * per_round]:
            if worst[c] <= tol or len(added) >= per_round:
                break
            n = normals[worst_face[c]]
            if added and (np.asarray(added) @ n).max() > 1 - 1e-9:
                continue
            added.append(n)
        dirs = np.vstack([dirs, added])
    raise RuntimeError("no polytope within tolerance")


def thin(mesh, scale, lo, hi):
    """(thinned hull mesh, tolerance, exact outward error) for one piece."""
    vertices = np.asarray(mesh.vertices, dtype=float)
    tol = float(np.clip(scale * np.linalg.norm(np.ptp(vertices, axis=0)), lo, hi))
    corners = outer_polytope(vertices, 0.8 * tol)
    # Corners that coincide to a micrometre are one corner (qhull otherwise
    # leaves slivers between them and the hull is not a closed volume).
    corners = np.unique(np.round(corners, 6), axis=0)
    out = trimesh.Trimesh(vertices=corners).convex_hull
    out.merge_vertices()
    assert out.is_volume, "thinned hull is not a closed volume"
    corners = np.asarray(out.vertices, dtype=float)
    inside = ConvexHull(corners).equations
    assert (vertices @ inside[:, :3].T + inside[:, 3]).max() < 2e-6, "piece not contained"
    original = mesh.convex_hull
    _, dist, _ = trimesh.proximity.closest_point(original, corners)
    assert dist.max() <= tol, (dist.max(), tol)
    return out, tol, float(dist.max())


def main(argv):
    directory = argv[0]
    opt = dict(scale=0.004, lo=0.002, hi=0.003)
    for k in opt:
        if f"--{k}" in argv:
            opt[k] = float(argv[argv.index(f"--{k}") + 1])
    write = "--write" in argv
    orig = argv[argv.index("--orig") + 1] if "--orig" in argv else os.path.join(directory, "orig")
    total = [0, 0]
    for name in sorted(f for f in os.listdir(directory) if f.endswith(".obj")):
        path = os.path.join(directory, name)
        source = os.path.join(orig, name) if os.path.exists(os.path.join(orig, name)) else path
        mesh = trimesh.load(source, force="mesh", process=False)
        before = len(mesh.convex_hull.vertices)
        out, tol, err = thin(mesh, **opt)
        total[0] += before
        total[1] += len(out.vertices)
        print(
            f"{name:32s} hull vertices {before:5d} -> {len(out.vertices):4d}   tolerance "
            f"{tol * 1e3:.2f} mm, outside by {err * 1e3:.2f} mm, volume +{(out.volume / mesh.convex_hull.volume - 1) * 100:.1f}%"
        )
        if write:
            os.makedirs(orig, exist_ok=True)
            if not os.path.exists(os.path.join(orig, name)):
                shutil.copy2(path, os.path.join(orig, name))
            out.export(path)
    print(f"total hull vertices {total[0]} -> {total[1]}")


if __name__ == "__main__":
    main(sys.argv[1:])
