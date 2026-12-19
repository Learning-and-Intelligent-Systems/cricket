"""Exact self-collision census of the Vega 1 Pro's hulls as VAMP models them
(vg_common.vamp_hulls: the master's convex pieces, Coal convex hulls; the head
swept over its ranges; torso at its home; fingers open), over random confs of
the 14 arm joints within the master's limits. Every link pair that is neither
joined by a joint nor rigid in VAMP's model is scored: min distance and how
often the pair sits within 5/10/20/30 mm. Adapted from ../rainbow/exact_pairs.py.
    exact_pairs.py N_CONF OUT.npz [SEED] [WORKERS]"""
import itertools
import sys
import time

import numpy as np

THRESH = (0.0, 0.005, 0.010, 0.020, 0.030)


def setup():
    import coal

    from vg_common import vamp_hulls

    cvx, bs = {}, {}
    for l, hs in vamp_hulls().items():
        cvx[l] = []
        for h in hs:
            pts = coal.StdVec_Vec3s()
            pts.extend(list(np.asarray(h.vertices, dtype=float)))
            cvx[l].append(coal.Convex.convexHull(pts, False, "Qt"))
        V = np.vstack([h.vertices for h in hs])
        c = V.mean(axis=0)
        bs[l] = (c, np.linalg.norm(V - c, axis=1).max())
    return cvx, bs


def pairs_to_check():
    from vg_common import RIGID_GROUPS, adjacent_pairs, vamp_hulls

    links = list(vamp_hulls())
    adj = adjacent_pairs()
    return [(a, b) for a, b in itertools.combinations(links, 2)
            if frozenset((a, b)) not in adj and not any({a, b} <= g for g in RIGID_GROUPS)]


def work(args):
    Q, pairs = args
    import coal

    from vg_common import FK, MASTER, master_values

    cvx, bs = setup()
    fk = FK(MASTER)
    req, res = coal.DistanceRequest(), coal.DistanceResult()
    D = np.full((len(Q), len(pairs)), np.inf, dtype=np.float32)
    for i, q in enumerate(Q):
        T = fk(master_values(q))
        tf = {l: coal.Transform3s(T[l][:3, :3], T[l][:3, 3]) for l in cvx}
        wc = {l: T[l][:3, :3] @ bs[l][0] + T[l][:3, 3] for l in cvx}
        for k, (a, b) in enumerate(pairs):
            lb = np.linalg.norm(wc[a] - wc[b]) - bs[a][1] - bs[b][1]
            if lb > 0.05:
                D[i, k] = lb
                continue
            d = np.inf
            for ga in cvx[a]:
                for gb in cvx[b]:
                    res.clear()
                    d = min(d, coal.distance(ga, tf[a], gb, tf[b], req, res))
            D[i, k] = d
    return D


def main(n, out, seed=0, workers=6):
    from multiprocessing import get_context

    from vg_common import master_bounds, random_confs

    pairs = pairs_to_check()
    Q = random_confs(n, seed=seed, bounds=master_bounds())
    chunks = np.array_split(Q, workers * 4)
    t0 = time.time()
    with get_context("spawn").Pool(workers) as pool:
        Ds = pool.map(work, [(c, pairs) for c in chunks])
    D = np.vstack(Ds)
    print(f"{n} confs x {len(pairs)} pairs in {time.time() - t0:.0f}s")
    np.savez(out, D=D, Q=Q, pairs=np.array(pairs))
    summarize(D, pairs)


def summarize(D, pairs, top=None):
    rows = []
    for k, (a, b) in enumerate(pairs):
        d = D[:, k]
        rows.append((d.min(), a, b, [(d < t).mean() for t in THRESH]))
    rows.sort()
    print(f"{'pair':62s} {'min mm':>8s} " + " ".join(f"{'<' + str(int(1000 * t)) + 'mm%':>8s}" for t in THRESH))
    for dmin, a, b, fr in rows[: top or len(rows)]:
        if dmin > 0.06:
            break
        print(f"{a + ' -- ' + b:62s} {1000 * dmin:8.1f} " + " ".join(f"{100 * f:8.3f}" for f in fr))
    print("pairs with min distance > 60 mm:", sum(r[0] > 0.06 for r in rows), "of", len(rows))


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0,
         int(sys.argv[4]) if len(sys.argv) > 4 else 6)
