"""Shared pieces for spherizing the Dexmate Vega 1 Pro (Robotiq 2F-85 grippers)
against its working master (master/vega_1p_robotiq.urdf, make_master.py).
Adapted from ../rainbow/rb_common.py; the functions below the constants are
that file's, unchanged.

The VAMP model has 17 DOF [x, y, theta, L_arm_j1..7, R_arm_j1..7]. It fixes the
torso at TORSO_HOME (tlp 2026-12-15, below), the wheels and head at 0 and the Robotiq fingers open.
"""

import os
import re

import numpy as np
import trimesh
from lxml import etree

try:
    from qaa.asset_paths import qr_assets_path

    QAA = os.path.join(qr_assets_path(), "robots")
except ImportError:  # pragma: no cover
    QAA = os.environ.get("QAA_ROBOTS", "")

HERE = os.path.dirname(os.path.abspath(__file__))
MASTER = os.environ.get("SPHERIZE_MASTER", os.path.join(HERE, "master", "vega_1p_robotiq.urdf"))
PROFILE = os.environ.get("SPHERIZE_PROFILE", "vega_1p")
TEMPLATE = os.path.join(HERE, "template.urdf")

VAMP_JOINTS = ["x", "y", "theta"] + [f"L_arm_j{i}" for i in range(1, 8)] + [f"R_arm_j{i}" for i in range(1, 8)]
# tlp 2026-12-15: shoulders 25 cm forward of the 12-14 posture (16/54/38 deg,
# chest upright), chest pitched 45 deg forward: arm_center at x = +0.05,
# 1.145 m over the floor. Table-top reach 33% of grasp poses against 5%
# (~/qr_rig/runs/d1215/vega_torso/stage2_dense.json). The same values as
# qaa.robot_description.profiles.VEGA_TORSO.
TORSO_HOME = {"torso_j1": 0.3790235853039637, "torso_j2": 0.8234810190651285, "torso_j3": -0.34094072963628347}
HEAD_RANGE = {"head_j1": (-1.483, 1.483), "head_j2": (-2.792, 2.792), "head_j3": (-1.378, 1.483)}


def resolve(fn, urdf_dir):
    if fn.startswith("package://"):
        rel = fn[len("package://") :]
        for base in (QAA, os.path.dirname(QAA)):
            p = os.path.join(base, rel)
            if os.path.exists(p):
                return p
    return os.path.join(urdf_dir, fn)


def _origin(c):
    o = c.find("origin")
    xyz = [float(v) for v in ((o.get("xyz") if o is not None else None) or "0 0 0").split()]
    rpy = [float(v) for v in ((o.get("rpy") if o is not None else None) or "0 0 0").split()]
    T = trimesh.transformations.euler_matrix(*rpy, axes="sxyz")
    T[:3, 3] = xyz
    return T


def link_geoms(urdf=MASTER):
    """{link: [("mesh", hull) | ("sphere", centre, r, hull) | ("box", hull)]},
    each in the LINK frame. hull is the trimesh convex hull every consumer
    uses (for a sphere: a fine icosphere, used only for sampling/plots)."""
    t = etree.parse(urdf).getroot()
    out = {}
    for link in t.findall("link"):
        parts = []
        for c in link.findall("collision"):
            g = c.find("geometry")[0]
            T = _origin(c)
            if g.tag == "mesh":
                m = trimesh.load(resolve(g.get("filename"), os.path.dirname(urdf)), force="mesh")
                sc = g.get("scale")
                if sc:
                    m.apply_scale([float(v) for v in sc.split()])
                m.apply_transform(T)
                parts.append(("mesh", m.convex_hull))
            elif g.tag == "box":
                ext = [float(v) for v in g.get("size").split()]
                m = trimesh.creation.box(extents=ext)
                m.apply_transform(T)
                parts.append(("box", m))
            elif g.tag == "sphere":
                r = float(g.get("radius"))
                m = trimesh.creation.icosphere(subdivisions=4, radius=r)
                m.apply_translation(T[:3, 3])
                parts.append(("sphere", T[:3, 3].copy(), r, m))
            elif g.tag == "cylinder":
                m = trimesh.creation.cylinder(radius=float(g.get("radius")), height=float(g.get("length")))
                m.apply_transform(T)
                parts.append(("mesh", m.convex_hull))
        if parts:
            out[link.get("name")] = parts
    return out


def link_hulls(urdf=MASTER):
    """{link: [hull trimesh]} (spheres as fine icospheres)."""
    return {l: [p[-1] if p[0] == "sphere" else p[1] for p in ps] for l, ps in link_geoms(urdf).items()}


def link_spheres(urdf, merge_parts=True):
    """{link: [(centre, radius)]} of a spherized URDF; merge_parts folds the
    L__sN sub-links of split_urdf.py (identity fixed joints) back into L."""
    t = etree.parse(urdf).getroot()
    out = {}
    for link in t.findall("link"):
        name = link.get("name")
        key = name.split("__s")[0] if merge_parts else name
        s = []
        for c in link.findall("collision"):
            g = c.find("geometry")[0]
            if g.tag != "sphere":
                continue
            s.append((_origin(c)[:3, 3].copy(), float(g.get("radius"))))
        out.setdefault(key, []).extend(s)
    return out


def read_disabled(srdf):
    """Disabled pairs of an SRDF (regex: cricket's SRDFs carry '--' inside
    comments, which strict XML parsers reject)."""
    txt = open(srdf).read()
    txt = re.sub(r"<!--.*?-->", "", txt, flags=re.S)
    pat = re.compile(r'<disable_collisions\s+link1="([^"]+)"\s+link2="([^"]+)"')
    return {frozenset(m.groups()) for m in pat.finditer(txt)}


def rpy_mat(r, p, y):
    return trimesh.transformations.euler_matrix(r, p, y, axes="sxyz")[:3, :3]


def axis_rot(ax, t):
    ax = np.asarray(ax, float) / np.linalg.norm(ax)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


class FK:
    """URDF forward kinematics (revolute / continuous / prismatic / fixed).
    __call__(values: {joint: value}) -> {link: 4x4 world}; joints not given
    are 0 (except `defaults`)."""

    def __init__(self, urdf, defaults=None):
        r = etree.parse(urdf).getroot()
        self.joints = []
        for j in r.findall("joint"):
            o = j.find("origin")
            xyz = np.array([float(v) for v in ((o.get("xyz") if o is not None else None) or "0 0 0").split()])
            rpy = [float(v) for v in ((o.get("rpy") if o is not None else None) or "0 0 0").split()]
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = rpy_mat(*rpy), xyz
            ax = j.find("axis")
            lim = j.find("limit")
            self.joints.append(
                dict(
                    name=j.get("name"),
                    type=j.get("type"),
                    parent=j.find("parent").get("link"),
                    child=j.find("child").get("link"),
                    T=T,
                    axis=[float(v) for v in ax.get("xyz").split()] if ax is not None else [1, 0, 0],
                    lo=float(lim.get("lower")) if lim is not None and lim.get("lower") else None,
                    hi=float(lim.get("upper")) if lim is not None and lim.get("upper") else None,
                )
            )
        self.by_name = {j["name"]: j for j in self.joints}
        self.active = [j for j in self.joints if j["type"] in ("revolute", "continuous", "prismatic")]
        children = {j["child"] for j in self.joints}
        self.root = [l.get("name") for l in r.findall("link") if l.get("name") not in children][0]
        self.defaults = dict(defaults or {})
        # topological order
        order, have, pending = [], {self.root}, list(self.joints)
        while pending:
            rest = []
            for j in pending:
                if j["parent"] in have:
                    order.append(j)
                    have.add(j["child"])
                else:
                    rest.append(j)
            if len(rest) == len(pending):
                raise RuntimeError("disconnected URDF")
            pending = rest
        self.order = order

    def __call__(self, values):
        vals = dict(self.defaults)
        vals.update(values)
        out = {self.root: np.eye(4)}
        for j in self.order:
            T = out[j["parent"]] @ j["T"]
            q = vals.get(j["name"])
            if q is not None and j["type"] != "fixed":
                M = np.eye(4)
                if j["type"] == "prismatic":
                    M[:3, 3] = np.asarray(j["axis"], float) * q
                else:
                    M[:3, :3] = axis_rot(j["axis"], q)
                T = T @ M
            out[j["child"]] = T
        return out


def vamp_values(q23):
    return {n: float(v) for n, v in zip(VAMP_JOINTS, q23)}


def vamp_bounds(urdf=TEMPLATE):
    fk = FK(urdf)
    lo = np.array([fk.by_name[n]["lo"] for n in VAMP_JOINTS], float)
    hi = np.array([fk.by_name[n]["hi"] for n in VAMP_JOINTS], float)
    return lo, hi


def master_bounds(urdf=MASTER):
    """Master joint limits for the 23 VAMP DOF (base x/y +-2.5, theta +-pi)."""
    fk = FK(urdf)
    lo, hi = [], []
    for n in VAMP_JOINTS:
        j = fk.by_name[n]
        a = j["lo"] if j["lo"] is not None else -np.pi
        b = j["hi"] if j["hi"] is not None else np.pi
        lo.append(a)
        hi.append(b)
    return np.array(lo), np.array(hi)


def random_confs(n, seed=0, bounds=None, base_zero=True):
    lo, hi = bounds if bounds is not None else master_bounds()
    rng = np.random.default_rng(seed)
    Q = rng.uniform(lo, hi, size=(n, len(lo)))
    if base_zero:
        Q[:, :3] = 0.0
    return Q


def fib_sphere(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5**0.5) * i
    return np.column_stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)])


def hull_samples(hulls, n=20000, seed=0):
    rng = np.random.default_rng(seed)
    pts = []
    for h in hulls:
        surf, _ = trimesh.sample.sample_surface(h, n, seed=int(rng.integers(1 << 30)))
        pts.append(surf)
        pts.append(h.vertices)
    return np.vstack(pts)


def uncovered_depth(pts, spheres, chunk=20000):
    if not spheres:
        return np.full(len(pts), np.inf)
    C = np.array([c for c, _ in spheres])
    R = np.array([r for _, r in spheres])
    out = np.empty(len(pts))
    for i in range(0, len(pts), chunk):
        d = np.linalg.norm(pts[i : i + chunk, None, :] - C[None], axis=2) - R[None]
        out[i : i + chunk] = d.min(axis=1)
    return out  # > 0: outside every sphere by this much


def protrusion(spheres, hulls, n=400):
    """Distance from the union's boundary points to the hull (0 inside)."""
    if not spheres:
        return np.zeros(0)
    C = np.array([c for c, _ in spheres])
    R = np.array([r for _, r in spheres])
    u = fib_sphere(n)
    P = (C[:, None, :] + R[:, None, None] * u[None]).reshape(-1, 3)
    keep = np.ones(len(P), bool)
    for i in range(0, len(P), 20000):
        d = np.linalg.norm(P[i : i + 20000, None, :] - C[None], axis=2) - R[None]
        keep[i : i + 20000] = (d < -1e-6).sum(axis=1) == 0
    P = P[keep]
    out = np.full(len(P), np.inf)
    for h in hulls:
        _, dist, _ = trimesh.proximity.closest_point(h, P)
        inside = h.contains(P)
        out = np.minimum(out, np.where(inside, 0.0, dist))
    return out


def edge_samples_for(h, step=0.002):
    pts = []
    for a, b in h.vertices[h.edges_unique]:
        k = max(2, int(np.linalg.norm(b - a) / step) + 1)
        pts.append(a + np.linspace(0, 1, k)[:, None] * (b - a))
    return np.vstack(pts)


# ---- the Vega model as VAMP sees it -------------------------------------
RIGID_GROUPS = [  # links rigidly attached to each other in VAMP's 17-DOF model
    {"base", "B_wheel_l1", "B_wheel_l2", "L_wheel_l1", "L_wheel_l2", "R_wheel_l1", "R_wheel_l2",
     "back_lidar", "front_lidar", "L_base_cam", "R_base_cam", "F_base_cam", "B_base_cam",
     "torso_l1", "torso_l2", "torso_l3", "head_l1", "head_l2", "head_l3"},
] + [
    {f"{s}_arm_l7", f"{s}_arm_l8"} | {f"{s}_robotiq_85_{n}" for n in (
        "base_link", "left_knuckle_link", "right_knuckle_link", "left_finger_link", "right_finger_link",
        "left_inner_knuckle_link", "right_inner_knuckle_link", "left_finger_tip_link", "right_finger_tip_link")}
    for s in "LR"
]
SWEPT_INTO = {"head_l1": "head_l3", "head_l2": "head_l3"}


def vamp_hulls():
    """{link: [hull]} as VAMP's model has them: the master's pieces, the head
    as one swept hull on head_l3 (respherize.SWEEP)."""
    from respherize import SWEEP, swept_hull

    H = link_hulls(MASTER)
    for l in SWEPT_INTO:
        H.pop(l, None)
    for l, spec in SWEEP.items():
        H[l] = [swept_hull(l, spec)]
    return H


def adjacent_pairs(urdf=None):
    """Link pairs joined by a joint, with massless frames (no geometry) skipped:
    each link with geometry and its nearest ancestor with geometry."""
    fk = FK(urdf or MASTER)
    geo = set(link_hulls(MASTER))
    parent = {j["child"]: j["parent"] for j in fk.joints}
    out = set()
    for l in geo:
        p = parent.get(l)
        while p is not None and p not in geo:
            p = parent.get(p)
        if p is not None:
            out.add(frozenset((l, p)))
    return out


def mirror(name):
    if name.startswith("L_"):
        return "R_" + name[2:]
    if name.startswith("R_"):
        return "L_" + name[2:]
    return name


def master_values(q17):
    """Joint values of the master for a VAMP conf: torso at its home."""
    v = dict(TORSO_HOME)
    v.update(vamp_values(q17))
    return v
