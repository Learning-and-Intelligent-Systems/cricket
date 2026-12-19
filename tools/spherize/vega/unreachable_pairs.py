"""Which of the Vega's link pairs can never touch? For every link pair the self
check tests (kinsim's own list: the master's hulls, the profile's exclusions
taken out), the least distance between their hulls over the joints that move
one link against the other: the arm joints, the head joints and each gripper's
opening, within the master's limits; the profile's frozen joints (torso,
wheels) held where the profile holds them.

    unreachable_pairs.py OUT.json [WORKERS]

Per pair: the joints on the tree path between the two links are the only ones
that matter. None: the distance is a constant. One: a sweep of 720 values. Two:
a 90 x 90 grid. More: 4,000 random confs. Then, from the 4 closest, a bounded
local search (Powell). A pair is written as unreachable when that least
distance is above MARGIN for its case: 2 mm for a constant, 10 mm for one
joint, 50 mm otherwise (a search over many joints can miss its minimum by more).
The file records the frozen joints it was computed at: the pairs are only
unreachable for that torso posture.
"""
import json
import sys
from multiprocessing import Pool

import numpy as np

MARGIN = {0: 0.002, 1: 0.010}
MARGIN_MANY = 0.050
_W = {}


def setup():
    import coal
    import pinocchio as pin
    from qaa.asset_paths import qr_assets_path
    from qaa.kinsim.robots import make_world, vega_1p_spec
    from qaa.robot_description.profiles import PROFILES

    spec = vega_1p_spec(qr_assets_path())
    world = make_world(spec)
    model, cmodel = world.model, world.collision_model
    data, cdata = model.createData(), cmodel.createData()
    frozen = dict(PROFILES["vega_1p"].freeze)
    q0 = pin.neutral(model)
    for name, value in frozen.items():
        if model.existJointName(name):
            q0[model.joints[model.getJointId(name)].idx_q] = value
    # Parameters: one per arm and head joint, one per gripper (its opening).
    params = []  # (name, lo, hi, [(idx_q, multiplier)], joint ids)
    for chain in ("right_arm", "left_arm", "head"):
        for jn in spec.chains[chain]:
            jid = model.getJointId(jn)
            iq = model.joints[jid].idx_q
            params.append(
                (jn, model.lowerPositionLimit[iq], model.upperPositionLimit[iq], [(iq, 1.0)], {jid})
            )
    for hand, g in spec.grippers.items():
        ids = [model.getJointId(j) for j in g.joints]
        params.append(
            (
                f"{hand}_gripper",
                0.0,
                1.0,
                [(model.joints[i].idx_q, c) for i, c in zip(ids, g.closed_values)],
                set(ids),
            )
        )
    gos = cmodel.geometryObjects
    links = [model.frames[go.parentFrame].name for go in gos]
    # kinsim's own pair rule (KinematicWorld._self_collision_pairs) with the
    # profile's exclusions, less the pairs an earlier run of this script wrote:
    # every run tests the full list again.
    from qaa.robot_description import derived
    from qaa.robot_description.derive import unreachable_exclusions

    profile = PROFILES["vega_1p"]
    excluded = {frozenset(p) for p in derived(profile).self_collision_exclusions}
    excluded -= {frozenset(p) for p in unreachable_exclusions(profile)}
    by_pair = {}
    for i in range(len(gos)):
        for j in range(i + 1, len(gos)):
            ji, jj = gos[i].parentJoint, gos[j].parentJoint
            if ji == jj or model.parents[ji] == jj or model.parents[jj] == ji:
                continue
            if frozenset((links[i], links[j])) in excluded:
                continue
            by_pair.setdefault(tuple(sorted((links[i], links[j]))), []).append((i, j))

    def ancestors(jid):
        out = set()
        while jid > 0:
            out.add(jid)
            jid = model.parents[jid]
        return out

    path = {}
    for pair, gs in by_pair.items():
        i, j = gs[0]
        between = ancestors(gos[i].parentJoint) ^ ancestors(gos[j].parentJoint)
        path[pair] = [k for k, p in enumerate(params) if p[4] & between]
    _W.update(
        pin=pin, coal=coal, model=model, cmodel=cmodel, data=data, cdata=cdata, q0=q0,
        params=params, by_pair=by_pair, path=path, frozen=frozen,
    )
    return sorted(by_pair)


def _distance(pair, ks, x):
    w = _W
    q = w["q0"].copy()
    for k, v in zip(ks, x):
        for iq, mult in w["params"][k][3]:
            q[iq] = v * mult
    pin, coal = w["pin"], w["coal"]
    pin.forwardKinematics(w["model"], w["data"], q)
    gos = w["cmodel"].geometryObjects
    best = np.inf
    req = coal.DistanceRequest()
    for i, j in w["by_pair"][pair]:
        ti = w["data"].oMi[gos[i].parentJoint] * gos[i].placement
        tj = w["data"].oMi[gos[j].parentJoint] * gos[j].placement
        res = coal.DistanceResult()
        best = min(
            best,
            coal.distance(
                gos[i].geometry, coal.Transform3s(ti.rotation, ti.translation),
                gos[j].geometry, coal.Transform3s(tj.rotation, tj.translation), req, res,
            ),
        )
    return best


def one(pair):
    from scipy.optimize import minimize

    if not _W:
        setup()
    ks = _W["path"][pair]
    lo = np.array([_W["params"][k][1] for k in ks])
    hi = np.array([_W["params"][k][2] for k in ks])
    if not ks:
        return pair, 0, _distance(pair, ks, [])
    import zlib

    rng = np.random.default_rng(zlib.crc32("|".join(pair).encode()))
    if len(ks) == 1:
        xs = np.linspace(lo, hi, 720)
    elif len(ks) == 2:
        a, b = np.meshgrid(np.linspace(lo[0], hi[0], 90), np.linspace(lo[1], hi[1], 90))
        xs = np.stack([a.ravel(), b.ravel()], axis=1)
    else:
        xs = rng.uniform(lo, hi, (4000, len(ks)))
    ds = np.array([_distance(pair, ks, x) for x in xs])
    best = ds.min()
    for s in np.argsort(ds)[:4]:
        if best <= 0:
            break
        r = minimize(
            lambda x: _distance(pair, ks, np.clip(x, lo, hi)), xs[s], method="Powell",
            bounds=list(zip(lo, hi)), options={"maxfev": 600, "xtol": 1e-3, "ftol": 1e-5},
        )
        best = min(best, float(r.fun))
    return pair, len(ks), float(best)


def main(out, workers=8):
    pairs = setup()
    with Pool(workers) as pool:
        rows = pool.map(one, pairs, chunksize=8)
    unreachable = []
    for pair, k, d in rows:
        if d > MARGIN.get(k, MARGIN_MANY):
            unreachable.append([pair[0], pair[1], round(d * 1e3, 1), k])
    doc = {
        "what": "Link pairs that cannot touch: [link, link, least hull distance (mm), joints between them]. "
        "Written by cricket tools/spherize/vega/unreachable_pairs.py; valid for these frozen joints only.",
        "frozen": _W["frozen"],
        "margins_mm": {"0": 2, "1": 10, "more": 50},
        "pairs": sorted(unreachable),
    }
    with open(out, "w") as f:
        json.dump(doc, f, indent=1)
    kept = [(p, k, d) for p, k, d in rows if d <= MARGIN.get(k, MARGIN_MANY)]
    print(f"link pairs tested {len(rows)}; unreachable {len(unreachable)}; kept {len(kept)}")
    print("kept pairs that never came within 0:", sum(d > 0 for _, _, d in kept))
    with open(out.replace(".json", "_all.json"), "w") as f:
        json.dump([[p[0], p[1], k, round(d * 1e3, 2)] for p, k, d in sorted(rows)], f)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8)
