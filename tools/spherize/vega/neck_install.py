"""Put the neck's finer collision pieces (neck_cut.py, then thin_collision.py
at 0.5 mm) into the Vega master: the head links' pieces and the torso yoke's
(Dexmate's torso_l3 p5-p8) are replaced, in the mesh directory and the URDF.

usage: neck_install.py VEGA_DESCRIPTION_DIR PIECES_DIR"""
import copy, glob, os, re, shutil, sys
from lxml import etree

d, src = sys.argv[1], sys.argv[2]
cdir = os.path.join(d, "meshes/collision")
urdf = os.path.join(d, "vega_1p_robotiq.urdf")
tree = etree.parse(urdf, etree.XMLParser(remove_blank_text=False)); root = tree.getroot()
REPLACED = {"head_l1": None, "head_l2": None, "head_l3": None, "torso_l3": ("__p5", "__p6", "__p7", "__p8")}
key = lambda f: int(re.search(r"__n(\d+)\.obj$", f).group(1))
for link, only in REPLACED.items():
    L = root.find(f"link[@name='{link}']")
    cols = L.findall("collision")
    gone = [c for c in cols if only is None or any(s in c.find("geometry/mesh").get("filename") for s in only)]
    assert gone, link
    model = gone[0]; at = list(L).index(gone[-1]) + 1
    new = sorted(glob.glob(os.path.join(src, f"{link}__n*.obj")), key=key)
    assert new, link
    for k, f in enumerate(new):
        c = copy.deepcopy(model)
        c.find("geometry/mesh").set("filename", f"package://vega_description/meshes/collision/{os.path.basename(f)}")
        L.insert(at + k, c)
        shutil.copy(f, cdir)
    for c in gone:
        os.remove(os.path.join(cdir, os.path.basename(c.find("geometry/mesh").get("filename"))))
        L.remove(c)
    print(f"{link}: {len(gone)} pieces out, {len(new)} in; the link now has {len(L.findall('collision'))}")
tree.write(urdf, xml_declaration=True, encoding="utf-8")
