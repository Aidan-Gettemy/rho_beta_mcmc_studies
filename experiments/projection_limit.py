"""Limit of the projection (paper, Appendix A.1, Corollary 1 and Table tab:projection-limit).

As the number r of global KLE modes grows, the projected multiscale field Y_proj = T_r T_r^+ Y_MSM approaches the
stitched field Y_MSM and equals it at r = N. On the 32x32 grid, squared exponential covariance with ell = 0.1, 4x4
partition with 4 local modes per subdomain, over 200 draws of c ~ N(0, I_p):
  - relative distance ||Y_MSM - Y_proj|| / ||Y_MSM||;
  - mean absolute jump across the interface x = 1/4 (the two cell columns on either side), projected / stitched.
The projector is built from the orthonormal Nystrom eigenvectors, T_r T_r^+ = V_r V_r^T, which stays defined up to
r = N, whereas T_r itself cannot be formed once the computed eigenvalues reach round-off (also reported).

    python experiments/projection_limit.py        # writes tables/projection_limit/{projection_limit.json, .tex}
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import _common

N_GRID, ELL, K, LD, N_DRAWS, SEED = 32, 0.1, 4, 4, 200, 0
RS = (64, 128, 256, 512, 768, 1000, 1024)


def main():
    n = N_GRID; h = 1.0 / n; N = n * n
    x = (np.arange(n) + 0.5) * h
    X, Yc = np.meshgrid(x, x, indexing="ij")              # cell a = ix * n + iy
    P = np.c_[X.ravel(), Yc.ravel()]
    C = np.exp(-((P[:, None, :] - P[None, :, :]) ** 2).sum(-1) / (2 * ELL ** 2))
    lam, V = np.linalg.eigh(h * h * C)                    # Nystrom, midpoint rule: h^2 C v = lambda v
    o = np.argsort(lam)[::-1]; lam, V = lam[o], V[:, o]

    s = n // K; E = np.zeros((N, K * K * LD))            # stitched local KLE matrix, columns sqrt(mu) psi / h
    for i in range(K * K):
        a, b = divmod(i, K)
        idx = np.array([(a * s + u) * n + b * s + v for u in range(s) for v in range(s)])
        mu, W = np.linalg.eigh(h * h * C[np.ix_(idx, idx)])
        oo = np.argsort(mu)[::-1][:LD]
        E[idx, i * LD:(i + 1) * LD] = W[:, oo] / h * np.sqrt(mu[oo])

    c = np.random.default_rng(SEED).standard_normal((E.shape[1], N_DRAWS))
    Y = E @ c
    left, right = np.arange(n) + (s - 1) * n, np.arange(n) + s * n    # cell columns ix = 7 and 8 (x = 1/4)
    jump = lambda F: float(np.abs(F[right] - F[left]).mean())
    rows = []
    for r in RS:
        Vr = V[:, :r]
        Yp = Vr @ (Vr.T @ Y)
        rel = float((np.linalg.norm(Y - Yp, axis=0) / np.linalg.norm(Y, axis=0)).mean())
        rows.append(dict(r=r, rel_distance=rel, jump_ratio=jump(Yp) / jump(Y)))
        print(f"r = {r:5d}: ||Y_MSM - Y_proj|| / ||Y_MSM|| = {rel:.3f}   jump projected / stitched = {rows[-1]['jump_ratio']:.2f}")
    rank = int((lam > 1e-14 * lam[0]).sum())
    print(f"eigenvalues above 1e-14 * lambda_1: {rank} of {N}; smallest computed eigenvalue {lam[-1]:.2e}")

    out = os.path.join(_common.REPO, "tables", "projection_limit")
    os.makedirs(out, exist_ok=True)
    json.dump(dict(setting=dict(grid=n, ell=ELL, partition=K, local_modes=LD, draws=N_DRAWS, seed=SEED),
                   rows=rows, eigs_above_1em14_lambda1=rank, n=N, smallest_eigenvalue=float(lam[-1])),
              open(os.path.join(out, "projection_limit.json"), "w"), indent=1)
    L = [r"\begin{tabular}{ccc}", r"\toprule",
         r"$r$ & $\|Y_{\text{MSM}}-Y_{\text{proj}}^{(r)}\|_2/\|Y_{\text{MSM}}\|_2$ & jump across $x=1/4$, projected / stitched \\",
         r"\midrule"]
    for w in rows:
        d = "0" if w["rel_distance"] < 5e-4 else f"{w['rel_distance']:.2f}"
        L.append(f"{w['r']} & {d} & {w['jump_ratio']:.2f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(out, "projection_limit.tex"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
