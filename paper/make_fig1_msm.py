"""
Figure 1: the goal of multiscale sampling (MSM) with projection.

Rows
  (a) prior samples, ell = 0.4 (global KLE, 98% energy)
  (b) prior samples, ell = 0.1 (global KLE, r = 64, the paper's setup)
  (c) the ell = 0.1 samples of (b) projected onto the space of local, discontinuous
      fields of the 4 x 4 decomposition (local KLE of each 8 x 8 block, first 4 modes): f_loc = sum_k sum_j <f|_k, psi_kj> psi_kj
  (d) the fields of (c) projected back onto the global ell = 0.1 KLE (L2 projection,
      theta = T^+ f_loc, f = T theta): continuous again
  (e) cumulative KLE energy sum_{k<=m} lambda_k / sum lambda against m for ell = 0.1
      and ell = 0.4, with the 90%, 95% and 99% crossings marked.

A block of side 1/4 at ell = 0.1 has ell / side = 0.4, so each local problem of (c)
is the ell = 0.4 problem of (a) rescaled: that is why (a) is shown.

Run from the repository root:  python paper/make_fig1_msm.py
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from brho.kle import build_kle                       # noqa: E402
from brho.multiscale import MSInnovation             # noqa: E402
from brho.physics2d import Darcy2D                   # noqa: E402
from brho.msm_local import KLE_ENERGY_R64            # noqa: E402

N_GRID, BLOCKS, LOCAL_DIM = 32, 4, 4
LEVELS = ((0.90, "-."), (0.95, "--"), (0.99, ":"))
N_CONTOUR = 21
N_SAMPLES, SEED = 4, 2026
OUT = os.path.join(os.path.dirname(__file__), "fig1_msm_projection")

phys = Darcy2D(N_GRID, bc="dirichlet")
pts, axes = phys.points, phys.axes
kle01 = build_kle(pts, axes, "sqexp", dict(ell=0.1, sigma2=1.0), energy=KLE_ENERGY_R64)
kle04 = build_kle(pts, axes, "sqexp", dict(ell=0.4, sigma2=1.0), energy=0.98)
assert kle01.r == 64, kle01.r
ms = MSInnovation(kle01, pts, "sqexp", dict(ell=0.1, sigma2=1.0),
                  blocks=BLOCKS, local_dim=LOCAL_DIM)

rng = np.random.default_rng(SEED)
f04 = kle04.field(kle04.sample_theta(rng, N_SAMPLES))
f01 = kle01.field(kle01.sample_theta(rng, N_SAMPLES))
f_loc = ms.local_field(ms.local_coeffs(f01.T).T)            # blockwise L2 projection
f_proj = kle01.field(np.array([kle01.project(f) for f in f_loc]))


def relerr(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def contour_blocks(ax, f, nb, levels, **kw):
    """Filled contours of a cell field f (cell index m = ix * n + iy), drawn block by
    block on an nb x nb partition so that jumps at the interfaces are not smoothed
    over.  In each block the outermost cell centres are moved to the block edges so
    the blocks tile the square."""
    F = f.reshape(N_GRID, N_GRID)                       # F[ix, iy]
    s = N_GRID // nb
    for bi in range(nb):
        for bj in range(nb):
            x = (np.arange(bi * s, (bi + 1) * s) + 0.5) / N_GRID
            y = (np.arange(bj * s, (bj + 1) * s) + 0.5) / N_GRID
            x[0], x[-1] = bi / nb, (bi + 1) / nb
            y[0], y[-1] = bj / nb, (bj + 1) / nb
            cs = ax.contourf(x, y, F[bi * s:(bi + 1) * s, bj * s:(bj + 1) * s].T,
                             levels=levels, extend="both", **kw)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
    return cs


# ------------------------------------------------------------------ figure
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9})
fig = plt.figure(figsize=(7.2, 10.2))
gs = GridSpec(5, N_SAMPLES + 1, figure=fig,
              width_ratios=[1] * N_SAMPLES + [0.06],
              height_ratios=[1, 1, 1, 1, 1.25], hspace=0.38, wspace=0.08)
vmax = np.percentile(np.abs(np.concatenate([f04, f01, f_loc, f_proj])), 99.5)
clev = np.linspace(-vmax, vmax, N_CONTOUR)
rows = [
    (f04, r"(a) $\ell=0.4$, global KLE ($r=%d$)" % kle04.r, None),
    (f01, r"(b) $\ell=0.1$, global KLE ($r=%d$)" % kle01.r, None),
    (f_loc, r"(c) (b) projected on local KLEs, $4\times4$ blocks ($p=%d$)" % ms.p, f01),
    (f_proj, r"(d) (c) projected on the global $\ell=0.1$ KLE", f01),
]
for i, (F, label, ref) in enumerate(rows):
    for j in range(N_SAMPLES):
        ax = fig.add_subplot(gs[i, j])
        im = contour_blocks(ax, F[j], BLOCKS if i == 2 else 1, clev, cmap="RdBu_r")
        ax.set_xticks([]); ax.set_yticks([])
        if i == 2:
            for t in np.arange(1, BLOCKS) / BLOCKS:
                ax.axvline(t, color="k", lw=0.5, alpha=0.6)
                ax.axhline(t, color="k", lw=0.5, alpha=0.6)
        if ref is not None:
            ax.text(0.03, 0.03, "%.2f" % relerr(F[j], ref[j]), transform=ax.transAxes,
                    fontsize=7, color="k",
                    bbox=dict(boxstyle="round,pad=0.15", fc="w", ec="none", alpha=0.8))
        if j == 0:
            ax.set_title(label, loc="left", fontsize=9)
    cax = fig.add_subplot(gs[i, -1])
    fig.colorbar(im, cax=cax, ticks=[-2, 0, 2])

# ---- (e) cumulative energy
ax = fig.add_subplot(gs[4, :])
mmax = 100
styles = {0.1: dict(color="#1f5aa6", ls="-"), 0.4: dict(color="#c2410c", ls="-")}
ymin = 0.0
for ell, K in ((0.1, kle01), (0.4, kle04)):
    lam = np.sort(K.lam_all)[::-1]
    c = np.cumsum(lam) / K.total
    m = np.arange(1, len(c) + 1)
    ax.plot(m[:mmax], c[:mmax], lw=1.6, label=r"$\ell=%.1f$" % ell, **styles[ell])
    for h, (lev, ls) in enumerate(LEVELS):
        k = int(np.searchsorted(c, lev) + 1)
        ax.axvline(k, color=styles[ell]["color"], ls=ls, lw=1.0)
        ax.annotate(str(k), xy=(k, 0.04 + 0.10 * h),
                    xycoords=("data", "axes fraction"), xytext=(2, 0),
                    textcoords="offset points", fontsize=8, color=styles[ell]["color"])
    print(f"ell={ell}:", {lev: int(np.searchsorted(c, lev) + 1) for lev, _ in LEVELS},
          f"r used = {K.r}; energy of first 4 modes = {c[3]:.3f}")
for lev, ls in LEVELS:
    ax.axhline(lev, color="0.5", ls=ls, lw=0.8)
for lev, ls in LEVELS:
    ax.plot([], [], color="0.3", ls=ls, lw=1.0, label="%d%% energy" % round(100 * lev))
ax.set_xlim(0, mmax); ax.set_ylim(0, 1.01)
ax.set_xlabel("number of KLE modes $m$")
ax.set_ylabel(r"$\Sigma_{k\leq m}\lambda_k \,/\, \Sigma_k\lambda_k$")
ax.set_title(r"(e) cumulative KLE energy, $32\times32$ grid", loc="left", fontsize=9)
ax.legend(loc="lower left", bbox_to_anchor=(0.60, 0.02), fontsize=8, frameon=False)
ax.spines[["top", "right"]].set_visible(False)

fig.savefig(OUT + ".png", dpi=200, bbox_inches="tight")
fig.savefig(OUT + ".pdf", bbox_inches="tight")
print("local dims per block:", ms.r_k, "p =", ms.p, "r_plus =", ms.r_plus,
      "tie-cut blocks:", sum(ms.tie_cut))
print("rel. err local:", [round(relerr(a, b), 3) for a, b in zip(f_loc, f01)])
print("rel. err proj :", [round(relerr(a, b), 3) for a, b in zip(f_proj, f01)])
print("wrote", OUT + ".png/.pdf")
