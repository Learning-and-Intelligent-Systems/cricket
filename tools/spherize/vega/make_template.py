"""The VAMP input template: the master's kinematics with every joint outside
VAMP_JOINTS fixed at its baked value (TORSO_HOME, everything else 0), no
geometry. respherize.py fills in the spheres.   make_template.py [OUT]"""
import sys

import numpy as np
from lxml import etree

from vg_common import MASTER, TEMPLATE, TORSO_HOME, VAMP_JOINTS, axis_rot, rpy_mat
import trimesh


def main(out=TEMPLATE):
    root = etree.parse(MASTER, etree.XMLParser(remove_comments=True)).getroot()
    root.set("name", "vega_1p")
    for l in root.findall("link"):
        for tag in ("visual", "collision", "inertial"):
            for e in l.findall(tag):
                l.remove(e)
    for j in root.findall("joint"):
        n = j.get("name")
        for tag in ("mimic", "dynamics", "safety_controller"):
            for e in j.findall(tag):
                j.remove(e)
        if n in VAMP_JOINTS:
            if j.get("type") == "continuous":  # VAMP samples a box
                j.set("type", "revolute")
                j.find("limit").set("lower", "-3.14159")
                j.find("limit").set("upper", "3.14159")
            continue
        if j.get("type") == "fixed":
            continue
        q = TORSO_HOME.get(n, 0.0)
        o = j.find("origin")
        if o is None:
            o = etree.SubElement(j, "origin", xyz="0 0 0", rpy="0 0 0")
        if q:
            R = rpy_mat(*[float(v) for v in (o.get("rpy") or "0 0 0").split()])
            R = R @ axis_rot([float(v) for v in j.find("axis").get("xyz").split()], q)
            M = np.eye(4)
            M[:3, :3] = R
            o.set("rpy", " ".join(f"{v:.10f}" for v in trimesh.transformations.euler_from_matrix(M, axes="sxyz")))
        j.set("type", "fixed")
        for tag in ("axis", "limit"):
            for e in j.findall(tag):
                j.remove(e)
    etree.indent(root, space="  ")
    etree.ElementTree(root).write(out, pretty_print=True, xml_declaration=True, encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
