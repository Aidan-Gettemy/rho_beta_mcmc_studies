"""Appendix figures: disc slices of the posterior mean and standard deviation of the log-permeability for pCN, GLAM one anchor with memory (2b) and
GLAM many anchors (3), with the reference on top of the mean figure.  Axis labels (x, y in mm) and the z level of each column in the title of the first row; one wide colour bar shared by every panel of a figure.

    python appendix_slices.py --slices runs/cluster/tables/logperm_slices/slices.npz --ref-y Yref_...dat --ref-k Kref_...dat [--levels 1 12 23 34 45]

Writes fig_slices_mean.png (rows: reference, pCN, GLAM one anchor, GLAM many anchors) and fig_slices_std.png (the last three rows).
The posterior mean (ln K, level about -30) is shifted by the constant between the reference files (Y_ref = ln K_ref + c) so that it is on the scale of
Y_ref; the standard deviation is unaffected.  Levels are 1-based z-layer indices (layer k is at z = k mm for the 45 mm / 45-cell domain).
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RegularGridInterpolator

N_FINE, TRIM = 300, 0.985


def disc(slice_xy, L=38.0):
    """slice_xy[i, j] (x = i, y = j) -> (image with y along rows, NaN outside the trimmed disc), as the MATLAB slice figures (linear interpolation)."""
    nx, ny = slice_xy.shape
    xc = (np.arange(nx) + 0.5) * L / nx
    yc = (np.arange(ny) + 0.5) * L / ny
    f = RegularGridInterpolator((xc, yc), slice_xy, bounds_error=False, fill_value=None)
    xf = np.linspace(0, L, N_FINE)
    X, Y = np.meshgrid(xf, xf, indexing="ij")
    img = f(np.stack([X.ravel(), Y.ravel()], 1)).reshape(N_FINE, N_FINE).T
    R = L / 2 * TRIM
    XX, YY = np.meshgrid(xf, xf)
    img[(XX - L / 2) ** 2 + (YY - L / 2) ** 2 > R ** 2] = np.nan
    return img


def make_figure(rows, cmap, vmin, vmax, path, zmm, width=12.5, cb_frac=0.05, cb_label=None, fs=16):
    """rows: list of lists of (nx, ny) slices, one list per row; one colour bar for all.  Titles (z in mm) over the first row only, x ticks and label under the
    last row, y ticks and label at the left of the first column."""
    nr, nc = len(rows), len(rows[0])
    mL, mR, mB, mT, g = 0.95, 1.95 if cb_label else 1.6, 0.85, 0.5, 0.14       # margins and gap, inches
    cell = (width - mL - mR - (nc - 1) * g) / nc
    H = mB + mT + nr * cell + (nr - 1) * g
    fig = plt.figure(figsize=(width, H))
    im = None
    for r, row in enumerate(rows):
        for c, s in enumerate(row):
            ax = fig.add_axes([(mL + c * (cell + g)) / width, (mB + (nr - 1 - r) * (cell + g)) / H, cell / width, cell / H])
            im = ax.imshow(disc(s), origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="bilinear", extent=[0, 38, 0, 38])
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.set_xticks([0, 10, 20, 30]); ax.set_yticks([0, 10, 20, 30])
            ax.tick_params(labelsize=fs - 2)
            if r < nr - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("x [mm]", fontsize=fs)
            if c > 0:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel("y [mm]", fontsize=fs)
            if r == 0:
                ax.set_title(f"z = {zmm[c]:g} mm", fontsize=fs + 2, fontweight="bold")
    x0 = (mL + nc * cell + (nc - 1) * g + 0.25) / width
    cax = fig.add_axes([x0, mB / H, cb_frac, (H - mB - mT) / H])
    cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=fs + 2, width=1, length=5)
    cb.outline.set_linewidth(1)
    if cb_label:
        cb.set_label(cb_label, fontsize=fs + 2)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slices", required=True)
    ap.add_argument("--ref-y", required=True)
    ap.add_argument("--ref-k", required=True)
    ap.add_argument("--levels", type=int, nargs="+", default=[1, 12, 23, 34, 45])
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--lz", type=float, default=45.0, help="domain height [mm]; layer k is labelled z = k * lz / nz")
    ap.add_argument("--cb-label", default=None, help="colour-bar label (default none)")
    a = ap.parse_args()
    z = np.load(a.slices)
    nx, ny, nz = [int(v) for v in z["grid"]]
    ref_y = np.loadtxt(a.ref_y)
    c = float(np.mean(ref_y - np.log(np.loadtxt(a.ref_k))))
    ref = ref_y.reshape((nx, ny, nz), order="F")
    k = [l - 1 for l in a.levels]
    names = ["pcn", "glam1_best", "glamN"]
    means = [[(z[f"mean_{n}"][:, :, i].astype(float) + c) for i in k] for n in names]
    stds = [[z[f"std_{n}"][:, :, i].astype(float) for i in k] for n in names]
    refs = [ref[:, :, i] for i in k]
    allm = np.concatenate([np.ravel(s) for row in [refs] + means for s in row])
    lo, hi = float(allm.min()), float(allm.max())
    zmm = [l * a.lz / nz for l in a.levels]
    make_figure([refs] + means, "jet", lo, hi, os.path.join(a.outdir, "fig_slices_mean.png"), zmm, cb_label=a.cb_label)
    alls = np.concatenate([np.ravel(s) for row in stds for s in row])
    make_figure(stds, "hot", 0.0, float(alls.max()), os.path.join(a.outdir, "fig_slices_std.png"), zmm, cb_label=a.cb_label)
    print(f"mean/ref range [{lo:.2f}, {hi:.2f}] (shift {c:.4f}); std range [0, {alls.max():.2f}]; levels {a.levels}")


if __name__ == "__main__":
    main()
