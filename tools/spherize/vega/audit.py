"""The spherized model's self-collision verdict (its spheres, its SRDF's
enabled pairs) against the exact hulls on the census's confs.
    audit.py SPHERIZED.urdf SRDF CENSUS.npz [N]"""
import itertools
import sys

import numpy as np

from vg_common import FK, link_spheres, read_disabled, vamp_values


def main(urdf, srdf, census, n=10000):
    d = np.load(census, allow_pickle=True)
    Q, D, P = d["Q"][:n], d["D"][:n], [frozenset(map(str, p)) for p in d["pairs"]]
    S = {l: (np.array([c for c, _ in s]), np.array([r for _, r in s])) for l, s in link_spheres(urdf).items() if s}
    dis = read_disabled(srdf)
    en = [(a, b) for a, b in itertools.combinations(S, 2) if frozenset((a, b)) not in dis]
    col = {p: k for k, p in enumerate(P)}
    fk = FK(urdf)
    bs = {l: (C.mean(0), (np.linalg.norm(C - C.mean(0), axis=1) + R).max()) for l, (C, R) in S.items()}
    sph = np.zeros((len(Q), len(en)), bool)
    for i, q in enumerate(Q):
        T = fk(vamp_values(q))
        W = {l: C @ T[l][:3, :3].T + T[l][:3, 3] for l, (C, R) in S.items()}
        wc = {l: T[l][:3, :3] @ bs[l][0] + T[l][:3, 3] for l in S}
        for k, (a, b) in enumerate(en):
            if np.linalg.norm(wc[a] - wc[b]) > bs[a][1] + bs[b][1]:
                continue
            dd = np.linalg.norm(W[a][:, None] - W[b][None], axis=2) - S[a][1][:, None] - S[b][1][None]
            sph[i, k] = dd.min() < 0
    exact_en = np.stack([D[:, col[frozenset(p)]] <= 0 for p in en], 1)
    exact_any = (D <= 0).any(1)
    v_sph, v_ex = sph.any(1), exact_any
    print(f"{len(Q)} confs, {len(en)} enabled pairs, {sum(len(R) for _, R in S.values())} spheres")
    print(f"exact: {100 * v_ex.mean():.1f}% in self-collision; spheres: {100 * v_sph.mean():.1f}%")
    print(f"false-valid (exact collides, spheres free): {int((v_ex & ~v_sph).sum())}")
    print(f"false-invalid among exact-free confs: {100 * (v_sph & ~v_ex).sum() / max(1, (~v_ex).sum()):.1f}%")
    print(f"enabled pair missed by its spheres (must be 0): {int((exact_en & ~sph).sum())}")
    spur = (sph & ~exact_en).mean(0)
    for k in np.argsort(-spur)[:12]:
        print(f"   spurious {100 * spur[k]:5.2f}%  exact {100 * exact_en[:, k].mean():5.2f}%  {en[k][0]} -- {en[k][1]}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 10000)
