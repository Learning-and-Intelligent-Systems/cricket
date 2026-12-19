"""A built Vega kernel against the Python sphere computation and the exact hulls.
    kernel_check.py VAMPDIR SPHERIZED.urdf SRDF CENSUS.npz [N] [MODULE]
Self-collision only (empty environment), base at 0: the kernel's validate()
must equal the direct sphere verdict on every conf, and never pass a conf the
exact hulls reject."""
import itertools
import sys
import time

import numpy as np

from vg_common import FK, VAMP_JOINTS, link_spheres, read_disabled, vamp_values


def main(vdir, urdf, srdf, census, n=6000, module="vega"):
    sys.path.insert(0, vdir)
    import vamp

    assert vamp.__file__.startswith(vdir), vamp.__file__
    r = getattr(vamp, module)
    names = list(r.joint_names())
    print(module, "dimension", len(names), "spheres", r.n_spheres(), "| joint order:", names)
    perm = [VAMP_JOINTS.index(j) for j in names]
    d = np.load(census, allow_pickle=True)
    Q, D = d["Q"][:n], d["D"][:n]
    env = vamp.Environment()
    Qk = Q[:, perm].astype(np.float32)
    t0 = time.perf_counter()
    vk = np.array([r.validate(q, env) for q in Qk])
    dt = time.perf_counter() - t0
    S = {l: (np.array([c for c, _ in s]), np.array([x for _, x in s])) for l, s in link_spheres(urdf, merge_parts=False).items() if s}
    dis = read_disabled(srdf)
    en = [(a, b) for a, b in itertools.combinations(S, 2) if frozenset((a, b)) not in dis]
    fk = FK(urdf)
    bs = {l: (C.mean(0), (np.linalg.norm(C - C.mean(0), axis=1) + R).max()) for l, (C, R) in S.items()}
    vs = np.ones(len(Q), bool)
    margin = np.full(len(Q), np.inf)
    for i, q in enumerate(Q):
        T = fk(vamp_values(q))
        W = {l: C @ T[l][:3, :3].T + T[l][:3, 3] for l, (C, R) in S.items()}
        wc = {l: T[l][:3, :3] @ bs[l][0] + T[l][:3, 3] for l in S}
        for a, b in en:
            if np.linalg.norm(wc[a] - wc[b]) > bs[a][1] + bs[b][1] + 0.01:
                continue
            m = (np.linalg.norm(W[a][:, None] - W[b][None], axis=2) - S[a][1][:, None] - S[b][1][None]).min()
            margin[i] = min(margin[i], m)
        vs[i] = margin[i] >= 0
    ex = ~(D <= 0).any(1)
    dif = vk != vs
    print(f"{len(Q)} confs: kernel valid {100 * vk.mean():.1f}%, sphere computation valid {100 * vs.mean():.1f}%, exact valid {100 * ex.mean():.1f}%")
    print(f"kernel != sphere computation: {int(dif.sum())}" + (f" (their sphere margins, mm: {np.round(1000 * np.sort(np.abs(margin[dif]))[-5:], 4)})" if dif.any() else ""))
    print(f"kernel passes a conf the exact hulls reject: {int((vk & ~ex).sum())}")
    print(f"validate(), empty environment: {1e6 * dt / len(Q):.2f} us per conf")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[2], a[3], int(a[4]) if len(a) > 4 else 6000, a[5] if len(a) > 5 else "vega")
