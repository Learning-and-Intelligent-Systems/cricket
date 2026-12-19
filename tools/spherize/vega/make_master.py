"""Working master URDF for the Dexmate Vega 1 Pro with Robotiq 2F-85 grippers.

  make_master.py DEXMATE_REPO OUT_DIR [--no_ft]

Inputs: Dexmate's body file robots/humanoid/vega_1p/vega_1p[_no_ft].urdf
(release 0.9.0, Apache-2.0) and the Robotiq 2F-85 subtree of QAA's FR3 master
(franka_description/fr3_robotiq_2f_85.urdf). Output: OUT_DIR/vega_1p_robotiq.urdf
with OUT_DIR/meshes/. What is changed against Dexmate's file:

  - the planner's base joints world_link -> x -> y -> theta -> base, the base
    frame lifted so the wheels' lowest point is at world z = 0;
  - every collision mesh that is several convex pieces in one file is split
    into one collision element per piece (every consumer hulls a collision
    mesh: torso_l3's single hull has 2.4 times its pieces' volume);
  - links Dexmate gives no collision (wheel forks, lidars, base cameras) get
    the hull of their visual mesh;
  - a Robotiq 2F-85 on each flange frame (L_ee, R_ee; +Z out of the flange),
    links prefixed L_ / R_, tool frames tcp_left / tcp_right. ADAPTER (m) is
    the plate between flange and gripper base: 0 until the hardware is known.
"""
import copy
import os
import shutil
import sys

import numpy as np
import trimesh
from lxml import etree

ADAPTER = 0.0
VISUAL_HULL_LINKS = ("B_wheel_l1", "R_wheel_l1", "L_wheel_l1", "back_lidar", "front_lidar",
                     "L_base_cam", "R_base_cam", "F_base_cam", "B_base_cam")
ROBOTIQ_SKIP = ("wrist_camera_link",)


def T_of(e):
    o = e.find("origin")
    xyz = [float(v) for v in ((o.get("xyz") if o is not None else None) or "0 0 0").split()]
    rpy = [float(v) for v in ((o.get("rpy") if o is not None else None) or "0 0 0").split()]
    T = trimesh.transformations.euler_matrix(*rpy, axes="sxyz")
    T[:3, 3] = xyz
    return T


def main(repo, out, no_ft=False):
    from qaa.asset_paths import qr_assets_path

    body = os.path.join(repo, "robots/humanoid/vega_1p", "vega_1p_no_ft.urdf" if no_ft else "vega_1p.urdf")
    bdir = os.path.dirname(body)
    mdir = os.path.join(out, "meshes")
    os.makedirs(mdir, exist_ok=True)
    src = etree.parse(body, etree.XMLParser(remove_comments=True)).getroot()
    root = etree.Element("robot", name="vega_1p_robotiq")
    for n in ("world_link", "base_link_0", "base_link_1"):
        etree.SubElement(root, "link", name=n)

    def copy_mesh(fn, sub):
        dst = os.path.join(mdir, sub, os.path.basename(fn))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if not os.path.exists(dst):
            shutil.copy(os.path.join(bdir, fn), dst)
        return os.path.relpath(dst, out)

    report = []
    for link in src.findall("link"):
        link = copy.deepcopy(link)
        name = link.get("name")
        for v in link.findall("visual"):
            g = v.find("geometry/mesh")
            g.set("filename", copy_mesh(g.get("filename"), "visual"))
        for c in link.findall("collision"):
            g = c.find("geometry/mesh")
            m = trimesh.load(os.path.join(bdir, g.get("filename")), force="mesh", process=False)
            pieces = m.split(only_watertight=False)
            stem = os.path.basename(g.get("filename")).rsplit(".", 1)[0]
            if len(pieces) == 1:
                g.set("filename", copy_mesh(g.get("filename"), "collision"))
                continue
            at = list(link).index(c)
            link.remove(c)
            for i, p in enumerate(pieces):
                assert abs(p.volume) / p.convex_hull.volume > 0.995, (name, i)
                dst = os.path.join(mdir, "collision", f"{stem}__p{i}.obj")
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                p.export(dst)
                ci = copy.deepcopy(c)
                ci.find("geometry/mesh").set("filename", os.path.relpath(dst, out))
                link.insert(at + i, ci)
            report.append(f"{name}: {len(pieces)} pieces")
        if name in VISUAL_HULL_LINKS and link.find("collision") is None and link.find("visual") is not None:
            for i, v in enumerate(link.findall("visual")):
                m = trimesh.load(os.path.join(out, v.find("geometry/mesh").get("filename")), force="mesh", process=False)
                dst = os.path.join(mdir, "collision", f"{name}_visual_hull{i}.obj")
                m.convex_hull.export(dst)
                c = etree.SubElement(link, "collision")
                if v.find("origin") is not None:
                    c.append(copy.deepcopy(v.find("origin")))
                etree.SubElement(etree.SubElement(c, "geometry"), "mesh").set("filename", os.path.relpath(dst, out))
            report.append(f"{name}: collision = hull of its visual mesh")
        root.append(link)
    joints = [copy.deepcopy(j) for j in src.findall("joint")]

    # the Robotiq 2F-85, once per side
    fr3 = etree.parse(os.path.join(qr_assets_path(), "robots", "franka_description", "fr3_robotiq_2f_85.urdf"),
                      etree.XMLParser(remove_comments=True)).getroot()
    jb = {j.get("name"): j for j in fr3.findall("joint")}
    keep, frontier = [], ["robotiq_85_base_link"]
    while frontier:
        l = frontier.pop()
        keep.append(l)
        frontier += [j.find("child").get("link") for j in fr3.findall("joint")
                     if j.find("parent").get("link") == l and j.find("child").get("link") not in ROBOTIQ_SKIP]
    for side, tag in (("L", "left"), ("R", "right")):
        ren = lambda n: f"tcp_{tag}" if n == "tcp" else f"{side}_{n}"  # noqa: E731
        for l in fr3.findall("link"):
            if l.get("name") in keep:
                l2 = copy.deepcopy(l)
                l2.set("name", ren(l.get("name")))
                root.append(l2)
        mount = etree.Element("joint", name=f"{side}_robotiq_mount", type="fixed")
        etree.SubElement(mount, "origin", xyz=f"0 0 {ADAPTER}", rpy="0 0 0")
        etree.SubElement(mount, "parent", link=f"{side}_ee")
        etree.SubElement(mount, "child", link=ren("robotiq_85_base_link"))
        joints.append(mount)
        for j in fr3.findall("joint"):
            if j.find("parent").get("link") in keep and j.find("child").get("link") in keep:
                j2 = copy.deepcopy(j)
                j2.set("name", f"tcp_joint_{tag}" if j.get("name") == "tcp_joint" else f"{side}_{j.get('name')}")
                j2.find("parent").set("link", ren(j.find("parent").get("link")))
                j2.find("child").set("link", ren(j.find("child").get("link")))
                mim = j2.find("mimic")
                if mim is not None:
                    mim.set("joint", f"{side}_{mim.get('joint')}")
                joints.append(j2)

    # the floor: lowest point of the wheels with every joint at 0
    tmp = etree.Element("robot", name="tmp")
    for l in root.findall("link"):
        tmp.append(copy.deepcopy(l))
    for j in joints:
        tmp.append(copy.deepcopy(j))
    zmin = lowest_z(tmp, out, "base", ("B_wheel_l2", "L_wheel_l2", "R_wheel_l2"))
    for name, parent, child, axis, typ in (("x", "world_link", "base_link_0", "1 0 0", "prismatic"),
                                           ("y", "base_link_0", "base_link_1", "0 1 0", "prismatic"),
                                           ("theta", "base_link_1", "base", "0 0 1", "continuous")):
        j = etree.SubElement(root, "joint", name=name, type=typ)
        if name == "theta":
            etree.SubElement(j, "origin", xyz=f"0 0 {-zmin:.5f}", rpy="0 0 0")
        etree.SubElement(j, "parent", link=parent)
        etree.SubElement(j, "child", link=child)
        etree.SubElement(j, "axis", xyz=axis)
        if typ == "prismatic":
            etree.SubElement(j, "limit", effort="1000.0", lower="-2.5", upper="2.5", velocity="1.0")
        else:
            etree.SubElement(j, "limit", effort="1000.0", velocity="1.5708")
    for j in joints:
        root.append(j)
    etree.indent(root, space="  ")
    p = os.path.join(out, "vega_1p_robotiq.urdf")
    etree.ElementTree(root).write(p, pretty_print=True, xml_declaration=True, encoding="utf-8")
    print("\n".join(report))
    print(f"base frame {-1000 * zmin:.1f} mm above the floor; wrote {p}")


def lowest_z(root, out, base, links):
    par = {j.find("child").get("link"): j for j in root.findall("joint")}
    lk = {l.get("name"): l for l in root.findall("link")}
    z = np.inf
    for name in links:
        T, n = np.eye(4), name
        while n != base:
            T = T_of(par[n]) @ T
            n = par[n].find("parent").get("link")
        for c in lk[name].findall("collision"):
            m = trimesh.load(os.path.join(out, c.find("geometry/mesh").get("filename")), force="mesh", process=False)
            m.apply_transform(T @ T_of(c))
            z = min(z, m.bounds[0][2])
    return z


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(a[0], a[1], no_ft="--no_ft" in sys.argv)
