"""Figure: projected whitened fields next to the reference field (appendix of the beta-rho paper).

Top row: each field on the cylinder with one quarter removed (outer wall, top face and the two cut planes), as in
tracerconcentrationtest.m. Bottom row: the same field on the mid-height z-slice, drawn on the disc, as in
tracer_field_slices.m. Jet colormap, smooth (cubic) interpolation, one shared colour bar.

    python fig_field_check.py --fields YP_00001.npy YP_00002.npy YP_00003.npy YP_00004.npy \
        --ref-y Yref_dom38x38x45_mesh38x38x45_l2x2x2_ld500_gd4699.dat --out field_check_cylinder.png
    python fig_field_check.py --fields ... --ref-k Kref.dat ...      # reference given as K: log is taken
    python fig_field_check.py --demo --out preview.png                # stand-in Gaussian fields, for the layout only

All fields are stored one value per cell, x fastest (index = i + j*nx + k*nx*ny). The reference is centered and
scaled to unit variance, as in experiments/check_external_fields.py; the whitened fields are drawn as they are.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm, colors
from scipy.ndimage import map_coordinates

NX, NY, NZ = 38, 38, 45
LX, LY, LZ = 38.0, 38.0, 45.0
TRIM = 0.985                      # disc / cylinder radius as a fraction of LX/2 (as in the MATLAB scripts)
AZ, EL = -127.5, 22.0             # matplotlib azimuth of MATLAB's view(-37.5, 22): the cut quarter faces the camera


def to_xyz(v):
    return np.asarray(v, float).reshape(NZ, NY, NX).transpose(2, 1, 0)    # [i, j, k]


def sampler(V):
    """Cubic interpolation of the cell-centred field V[i, j, k] at physical points (x, y, z) in mm."""
    def f(x, y, z):
        c = np.stack([np.ravel(x) / LX * NX - 0.5, np.ravel(y) / LY * NY - 0.5, np.ravel(z) / LZ * NZ - 0.5])
        return map_coordinates(V, c, order=3, mode="nearest").reshape(np.shape(x))
    return f


PERM_LEVELS = [-1.7, -1.2, -0.7, 0.8, 1.5]      # iso-levels (field units), as permLevels in tracerconcentrationtest.m
PERM_ALPHA = [1.00, 0.65, 0.30, 0.16, 0.10]     # dense for low K (blue), light for high K (red)
CUT_ALPHA, WALL_ALPHA = 0.78, 0.20               # translucent jet slices on the cut faces, and the outer wall


def _quads(X, Y, Z):
    """Quadrilaterals of a structured surface grid, shape (n, 4, 3)."""
    P = np.stack([X, Y, Z], -1)
    return np.stack([P[:-1, :-1], P[1:, :-1], P[1:, 1:], P[:-1, 1:]], -2).reshape(-1, 4, 3)


def _centres(X):
    return 0.25 * (X[:-1, :-1] + X[1:, :-1] + X[1:, 1:] + X[:-1, 1:])


def draw_cylinder(ax, V, cmap, norm, up=2, n=170):
    """Cylinder with one quarter removed, drawn as in the log-perm panel of tracerconcentrationtest.m (permIsoMode):
    iso-surface cores inside the volume, light jet slices on the two cut faces and a faint jet outer wall. Every polygon
    goes into ONE collection, so matplotlib sorts them all by depth together."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from skimage.measure import marching_cubes
    f = sampler(V)
    xc, yc, R = LX / 2, LY / 2, TRIM * LX / 2
    a, e = np.deg2rad(AZ), np.deg2rad(EL)
    cam = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    polys, cols = [], []

    def add_surface(X, Y, Z, alpha):
        polys.append(_quads(X, Y, Z))
        c = cmap(norm(f(_centres(X), _centres(Y), _centres(Z)))).reshape(-1, 4)
        c[:, 3] = alpha
        cols.append(c)

    z = np.linspace(0, LZ, n)
    th = np.linspace(1.5 * np.pi, 3 * np.pi, 2 * n)            # outer wall: 270 deg round to 180 deg (quarter cut)
    T, Zw = np.meshgrid(th, z)
    add_surface(xc + R * np.cos(T), yc + R * np.sin(T), Zw, WALL_ALPHA)
    Rr, Zc = np.meshgrid(np.linspace(0, R, n // 2), z)
    add_surface(xc - Rr, yc + 0 * Rr, Zc, CUT_ALPHA)            # plane y = yc
    add_surface(xc + 0 * Rr, yc - Rr, Zc, CUT_ALPHA)            # plane x = xc
    # iso-surfaces of the field on a refined grid, closed at the boundary of the cut cylinder
    gx, gy, gz = (np.linspace(0, L, up * m + 1) for L, m in ((LX, NX), (LY, NY), (LZ, NZ)))
    X, Y, Z = np.meshgrid(gx, gy, gz, indexing="ij")
    G = f(X, Y, Z)
    outside = ((X - xc) ** 2 + (Y - yc) ** 2 > R ** 2) | ((X < xc) & (Y < yc))
    G[outside] = 0.0                                            # neutral value: between the negative and positive levels
    G = np.pad(G, 1, constant_values=0.0)
    h = np.array([gx[1] - gx[0], gy[1] - gy[0], gz[1] - gz[0]])
    for lev, al in zip(PERM_LEVELS, PERM_ALPHA):
        try:
            v, fc, nrm, _ = marching_cubes(G, lev, spacing=tuple(h))
        except (ValueError, RuntimeError):
            continue
        v = v - h                                                # undo the padding
        v[:, 2] = np.clip(v[:, 2], 0, LZ)
        tri = v[fc]
        fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
        shade = 0.55 + 0.45 * np.abs(fn @ cam)                   # headlight, as camlight('headlight') in MATLAB
        c = np.tile(np.array(cmap(norm(lev))), (len(tri), 1))
        c[:, :3] *= shade[:, None]
        c[:, 3] = al
        polys.append(tri if tri.shape[1] == 4 else np.concatenate([tri, tri[:, 2:3]], 1))
        cols.append(c)
    pc = Poly3DCollection(np.concatenate(polys), facecolors=np.concatenate(cols), edgecolors="none", linewidths=0,
                          antialiased=False)        # no seams between translucent polygons
    pc.set_zsort("average")
    ax.add_collection3d(pc)
    # outline: rims, the cut edges and the axis of the cut
    tt = np.linspace(1.5 * np.pi, 3 * np.pi, 400)
    lw, kc = 1.0, "k"
    for zz in (0, LZ):
        ax.plot(xc + R * np.cos(tt), yc + R * np.sin(tt), zz, color=kc, lw=lw)
    for ang in (np.pi, 1.5 * np.pi):
        ax.plot([xc + R * np.cos(ang)] * 2, [yc + R * np.sin(ang)] * 2, [0, LZ], color=kc, lw=lw)
    ax.plot([xc, xc], [yc, yc], [0, LZ], color=kc, lw=lw)
    ax.set_proj_type("ortho")
    ax.view_init(elev=EL, azim=AZ)
    ax.set_xlim(0, LX); ax.set_ylim(0, LY); ax.set_zlim(0, LZ)
    ax.set_box_aspect((LX, LY, LZ), zoom=1.18)
    ax.set_axis_off()


def disc(V, k, n=400):
    f = sampler(V)
    x = np.linspace(0, LX, n)
    X, Y = np.meshgrid(x, x)                                    # rows = y
    img = f(X, Y, np.full_like(X, (k + 0.5) * LZ / NZ))
    img[(X - LX / 2) ** 2 + (Y - LY / 2) ** 2 > (TRIM * LX / 2) ** 2] = np.nan
    return img


def demo_fields(m=5, ell=3.0, seed=3):
    """Stand-in unit-variance Gaussian fields (squared-exponential, correlation length ell cells), for the layout only."""
    rng = np.random.default_rng(seed)
    k = [np.fft.fftfreq(s) for s in (NX, NY, NZ)]
    K2 = sum(np.meshgrid(*[(2 * np.pi * kk) ** 2 for kk in k], indexing="ij"))
    amp = np.sqrt(np.exp(-K2 * ell ** 2 / 4))
    out = []
    for _ in range(m):
        F = np.real(np.fft.ifftn(amp * np.fft.fftn(rng.standard_normal((NX, NY, NZ)))))
        out.append((F - F.mean()) / F.std())
    return out


def make_figure(fields, titles, path, vlim=3.0, fs=17, cb_label="log-permeability (unit variance)"):
    nc = len(fields)
    W = 15.0
    mL, mR, g = 0.8, 1.55, 0.12                               # inches
    cell = (W - mL - mR - (nc - 1) * g) / nc
    h3d, h2d, mB, mT, gap = 1.4 * cell, cell, 0.75, 0.5, 0.05
    H = mB + h2d + gap + h3d + mT
    fig = plt.figure(figsize=(W, H))
    cmap, norm = plt.get_cmap("jet"), colors.Normalize(-vlim, vlim)
    kmid = NZ // 2
    for c, (V, t) in enumerate(zip(fields, titles)):
        x0 = (mL + c * (cell + g)) / W
        ax = fig.add_axes([x0 - 0.2 * cell / W, (mB + h2d + gap) / H, 1.6 * cell / W, h3d / H], projection="3d")
        ax.patch.set_visible(False)
        draw_cylinder(ax, V, cmap, norm)
        ax.text2D(0.5, 1.0, t, transform=ax.transAxes, ha="center", va="bottom", fontsize=fs + 5)
        ax2 = fig.add_axes([x0 + 0.12 * cell / W, mB / H, 0.88 * cell / W, 0.88 * h2d / H])
        ax2.imshow(disc(V, kmid), origin="lower", extent=[0, LX, 0, LY], cmap=cmap, norm=norm, interpolation="bilinear")
        for sp in ("top", "right"):
            ax2.spines[sp].set_visible(False)
        ax2.set_xticks([0, 10, 20, 30]); ax2.set_yticks([0, 10, 20, 30])
        ax2.tick_params(labelsize=fs - 1, length=6, width=1.2)
        ax2.set_xlabel("x [mm]", fontsize=fs)
        if c == 0:
            ax2.set_ylabel("y [mm]", fontsize=fs)
        else:
            ax2.set_yticklabels([])
    cax = fig.add_axes([(W - mR + 0.35) / W, mB / H, 0.32 / W, (H - mB - mT - 0.1) / H])
    cb = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.ax.tick_params(labelsize=fs + 1, length=7, width=1.2)
    cb.set_label(cb_label, fontsize=fs + 1)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fields", nargs="*", default=[])
    ap.add_argument("--ref-y", help="reference log-permeability, one value per cell")
    ap.add_argument("--ref-k", help="reference permeability K (log is taken)")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--title", default="s", help="sample titles are $<title>_1$, $<title>_2$, ...")
    ap.add_argument("--out", default="field_check_cylinder.png")
    a = ap.parse_args()
    if a.demo:
        fields = demo_fields()
    else:
        fields = [to_xyz(np.load(f)) for f in a.fields]
        r = np.loadtxt(a.ref_y) if a.ref_y else np.log(np.loadtxt(a.ref_k))
        fields.append(to_xyz((r - r.mean()) / r.std()))
    titles = [f"${a.title}_{{{i + 1}}}$" for i in range(len(fields) - 1)] + ["Reference"]
    make_figure(fields, titles, a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
