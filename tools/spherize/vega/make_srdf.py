"""The Vega 1 Pro VAMP SRDF, from the exact hulls as VAMP models them.

Checked: every link pair that can collide within VAMP's 17 DOF. Disabled:
  Adjacent  joined by a joint (nearest ancestor with geometry);
  Fixed     both links rigid in VAMP's model (base, wheels, torso and head are
            one body; each wrist with its gripper another);
  Never     the exact hulls never touch within the master limits: random
            census (exact_pairs.py), then the distance minimised over the
            joints between the two links (pair_minimize.py). A pair counts as
            collidable if its left/right mirror is.
A pair whose hulls ALWAYS overlap in the census is listed (ALWAYS) and
disabled: checking it would reject every conf; it needs a look.
    make_srdf.py SPHERIZED.urdf OUT.srdf CENSUS.npz [MIN.json ...]"""
import itertools
import json
import sys

import numpy as np

from vg_common import RIGID_GROUPS, adjacent_pairs, link_spheres, mirror


def main(sph_urdf, out, census, *mins):
    links = [l for l, s in link_spheres(sph_urdf, merge_parts=True).items() if s]
    d = np.load(census, allow_pickle=True)
    pairs = [frozenset(map(str, p)) for p in d["pairs"]]
    dmin = dict(zip(pairs, d["D"].min(axis=0).astype(float)))
    always = {p for p, hit in zip(pairs, (d["D"] <= 0).mean(axis=0)) if hit > 0.95}
    for m in mins:
        for k, v in json.load(open(m)).items():
            p = frozenset(k.split("|"))
            dmin[p] = min(dmin.get(p, np.inf), v["min"])
    adj = adjacent_pairs()
    rows = []
    for a, b in itertools.combinations(links, 2):
        p, pm = frozenset((a, b)), frozenset((mirror(a), mirror(b)))
        if p in adj:
            rows.append((a, b, "Adjacent", None))
        elif any(p <= g for g in RIGID_GROUPS):
            rows.append((a, b, "Fixed", None))
        elif p in always or pm in always:
            rows.append((a, b, "ALWAYS", dmin.get(p)))
        else:
            m = min(dmin.get(p, np.inf), dmin.get(pm, np.inf))
            if not np.isfinite(m):
                raise RuntimeError(f"no evidence for {a} -- {b}")
            rows.append((a, b, "Never" if m > 0 else "CHECK", m))
    n = {}
    for r in rows:
        n[r[2]] = n.get(r[2], 0) + 1
    lines = ['<?xml version="1.0" encoding="utf-8"?>', '<robot name="vega_1p">',
             f"  <!-- Vega 1 Pro VAMP self-collision pairs (tools/spherize/vega/make_srdf.py), {len(links)} links, "
             f"{len(rows)} pairs: {n.get('CHECK', 0)} checked; disabled: "
             + ", ".join(f"{k} {v}" for k, v in sorted(n.items()) if k != "CHECK") + ". -->"]
    for a, b, why, m in rows:
        if why != "CHECK":
            lines.append(f'  <disable_collisions link1="{a}" link2="{b}" reason="{"Always" if why == "ALWAYS" else why}"/>')
    lines.append("</robot>")
    open(out, "w").write("\n".join(lines) + "\n")
    print(f"{out}: {len(links)} links, {len(rows)} pairs -> checked {n.get('CHECK', 0)}; disabled", {k: v for k, v in n.items() if k != "CHECK"})
    print("ALWAYS overlapping:", [(a, b, round(1000 * m, 1)) for a, b, w, m in rows if w == "ALWAYS"])
    near = sorted((m, a, b) for a, b, w, m in rows if w == "Never" and m is not None and m < 0.02)
    print("Never pairs with min exact distance < 20 mm:", [(a, b, round(1000 * m, 1)) for m, a, b in near])
    print("checked pairs:", sorted((a, b) for a, b, w, m in rows if w == "CHECK" and a < mirror(a) + "~")[:400].__len__())


if __name__ == "__main__":
    main(*sys.argv[1:])
