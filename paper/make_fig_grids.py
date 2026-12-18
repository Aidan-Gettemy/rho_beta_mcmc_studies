"""
Figure: the primal (left) and dual (right) subdomain grids of the variance recovery
study (32 x 32 grid, ell = 0.1, 4 x 4 primal grid), drawn over its true log-permeability.
No panel titles: the paper caption says which panel is which.

Run from the repository root:  python paper/make_fig_grids.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(__file__), "..")
TRUTH = os.path.join(ROOT, "runs/msm_local_kle_2026-11/cal_l0.1_p_e0.0248/post/fields.npz")
OUT = os.path.join(os.path.dirname(__file__), "s1_grids")
NB = 4                                   # primal grid NB x NB; dual interfaces shifted by half a block
FS = 26                                  # drawn at 0.5 linewidth in the paper

f = np.load(TRUTH)["logk_true"]
n = int(round(np.sqrt(f.size)))
F = f.reshape(n, n)                      # F[ix, iy], cell index m = ix * n + iy
x = (np.arange(n) + 0.5) / n
x[0], x[-1] = 0.0, 1.0                   # stretch the outer cell centres to the edges so the field fills the square
lev = np.linspace(f.min(), f.max(), 21)

plt.rcParams.update({"font.size": FS})
fig, axs = plt.subplots(1, 2, figsize=(10.4, 5.0), gridspec_kw=dict(wspace=0.04))
primal = np.arange(1, NB) / NB
dual = (np.arange(NB) + 0.5) / NB
for ax, lines, dashed in ((axs[0], primal, None), (axs[1], dual, primal)):
    cs = ax.contourf(x, x, F.T, levels=lev, cmap="jet")
    if dashed is not None:
        for t in dashed:
            ax.axvline(t, color="w", ls="--", lw=1.4)
            ax.axhline(t, color="w", ls="--", lw=1.4)
    for t in lines:
        ax.axvline(t, color="k", lw=3)
        ax.axhline(t, color="k", lw=3)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(3)
cb = fig.colorbar(cs, ax=axs, fraction=0.03, pad=0.02, ticks=[-2, -1, 0, 1, 2])
cb.set_label(r"$\log\kappa$")
fig.savefig(OUT + ".png", dpi=200, bbox_inches="tight")
fig.savefig(OUT + ".pdf", bbox_inches="tight")
print("wrote", OUT + ".png/.pdf", "range", round(f.min(), 3), round(f.max(), 3))
