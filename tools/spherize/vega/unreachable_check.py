"""An independent check of unreachable_link_pairs.json: random confs of every
moving joint at once (arms, head, both grippers), and the least hull distance
any listed pair comes to.   unreachable_check.py N_CONF [SEED]"""
import json
import sys

import numpy as np

import unreachable_pairs as up

n, seed = int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 0
up.setup()
w = up._W
from qaa.asset_paths import qr_assets_path

doc = json.loads((qr_assets_path() / "robots/vega_description/unreachable_link_pairs.json").read_text())
listed = {tuple(sorted(p[:2])): p[2] for p in doc["pairs"]}
pin, coal = w["pin"], w["coal"]
gos = w["cmodel"].geometryObjects
links = [w["model"].frames[g.parentFrame].name for g in gos]
geoms = [(i, j) for i in range(len(gos)) for j in range(i + 1, len(gos)) if tuple(sorted((links[i], links[j]))) in listed]
centre = np.array([np.asarray(g.geometry.points()).mean(axis=0) for g in gos])
radius = np.array([np.linalg.norm(np.asarray(g.geometry.points()) - c, axis=1).max() for g, c in zip(gos, centre)])
ii, jj = np.array(geoms).T
rng = np.random.default_rng(seed)
lo = np.array([p[1] for p in w["params"]]); hi = np.array([p[2] for p in w["params"]])
least, tested = np.inf, 0
req = coal.DistanceRequest()
for _ in range(n):
    q = w["q0"].copy()
    for p, v in zip(w["params"], rng.uniform(lo, hi)):
        for iq, mult in p[3]:
            q[iq] = v * mult
    pin.forwardKinematics(w["model"], w["data"], q)
    tf = [w["data"].oMi[g.parentJoint] * g.placement for g in gos]
    c = np.array([t.act(ci) for t, ci in zip(tf, centre)])
    gap = np.linalg.norm(c[ii] - c[jj], axis=1) - radius[ii] - radius[jj]
    least = min(least, gap[gap >= 0.05].min(initial=np.inf))
    for k in np.flatnonzero(gap < 0.05):
        a, b = tf[ii[k]], tf[jj[k]]
        d = coal.distance(gos[int(ii[k])].geometry, coal.Transform3s(a.rotation, a.translation),
                          gos[int(jj[k])].geometry, coal.Transform3s(b.rotation, b.translation), req, coal.DistanceResult())
        tested += 1
        least = min(least, d)
print(f"{n} random confs, {len(listed)} listed pairs: least distance {least * 1e3:.1f} mm ({tested} exact tests)")
