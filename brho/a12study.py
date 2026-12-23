"""
Appendix A.12 of the paper, redesigned (docs/grid_and_comparison_redesign.md): the grid study and the comparison
of interface treatments and blocking, on the 32 x 32, ell = 0.1, r = 64 problem of truth 2026.

Problem (shared by both studies).
  * Dirichlet slab (p = 1 left, 0 right, no flow top and bottom) on an n x n grid, n = 32, 64 or 128.
  * Global KLE: squared exponential, ell = 0.1, sigma^2 = 1, r = 64 modes, Nystrom on a fixed nq x nq
    Gauss-Legendre rule extended to the cell centres (brho.gridstudy.GridKle), so every grid samples the SAME
    64 eigenfunctions and theta* is the same continuous field on every grid.
  * Truth: the true log-permeability of Figure 20 (truth 2026, 32 x 32, midpoint-rule KLE of the dd_end study,
    stored in TRUTH_FILE), projected onto this KLE: theta* = T^+ eta*_Fig20 (relative residual 0.17%).  T theta*
    is then the same continuous field on every grid and equals Figure 20's field to 0.17% on 32 x 32.  (The
    seed-2026 draw itself is NOT used: in this KLE's basis it is a different field.)  The noise vector is drawn
    from default_rng(2026) after 64 discarded normals.
  * Observations: the 512 black cells ((I + J) even) of the 32 x 32 grid; on finer grids the fine cell closest
    to the centre of each of those cells (gridstudy.centre_cell_indices, base 32, lower-left tie break).
  * Noise (paper eq. (noise)): d = p*_obs + eps ||p*_obs|| / sqrt(M) xi, eps = 0.0364.
  * Likelihood (paper eq. (likelihood)): Phi = ||d - p_obs||^2 / (2 sigma_R^2 ||d||^2),
    sigma_R = eps / sqrt(M) = 1.609e-3 (matched to the noise).

Fields from local coefficients c (MSM, blocks x blocks partition, local_dim modes per subdomain, p = 64):
  raw     eta = E c                    stitched, discontinuous
  proj    eta = T B c, B = T^+ E       projection onto the global KLE
  smooth  cells within hbar = ell / 2 of an interior interface are replaced by the plain average of the field
          over the disc of radius hbar (Ali et al.).  All-at-once: all bands from E c.  Partial updates: the
          moving subdomain gets its new raw field, its band is averaged from that and the STORED field of the
          others (history-dependent state, as in the original method).
  Local KLE of a subdomain of side s = 1 / blocks: the unit-square Nystrom KLE with correlation length ell / s,
  evaluated at the subdomain's cell centres mapped to [0, 1]^2 (sqrt(lambda) phi is invariant under this
  scaling, so the pointwise prior variance is the same as on the subdomain).

Arms: field in {global, raw, proj, smooth} x scan in {all, coord, sub1, sub16}.
  all    one group, all coordinates, one step size, target 25%
  coord    one coordinate at a time (cyclic), ONE step size shared by all coordinates, target 50%
  coord64  one coordinate at a time, one step size per coordinate, each to 50%
  sub1   one subdomain at a time (cyclic), one shared step size, target 50%
  sub16  one subdomain at a time, one step size per subdomain, each to 50%
Protocol: pilot (adaptation) -> freeze (median over chains) -> production from new prior draws, no adaptation.
"""
import numpy as np

from .gridstudy import GridKle, centre_cell_indices
from .kle import build_kle
from .physics2d import Darcy2D
from .samplers import StepAdapter

ELL, R, NQ, SEED = 0.1, 64, 40, 2026
EPS = 0.0364
TRUTH_FILE = "runs/msm_local_kle_2026-11/dd_end/l0.1/p/c_t2026/post/fields.npz"   # logk_true, 32 x 32, cell order
BASE = 32                         # observation grid
TARGET_ALL, TARGET_PART = 0.25, 0.50
FIELDS = ("global", "raw", "proj", "smooth")
SCANS = ("all", "coord", "coord64", "sub1", "sub16")


class Setup:
    def __init__(self, n=32, ell=ELL, r=R, nq=NQ, blocks=4, local_dim=4, hbar=None, msm=True):
        self.n, self.ell, self.r, self.nq = n, ell, r, nq
        self.phys = Darcy2D(n, bc="dirichlet")
        self.kle = GridKle(self.phys, ell, r, nq)
        self.T = self.kle.T
        self.N = self.T.shape[0]
        self.points = np.asarray(self.phys.points)
        self.Tpinv = np.linalg.pinv(self.T)
        self.obs = centre_cell_indices(n, BASE)
        if msm:
            self._build_msm(blocks, local_dim, ell / 2 if hbar is None else hbar)

    # ------------------------------------------------------------ MSM pieces
    def _build_msm(self, blocks, local_dim, hbar):
        self.blocks, self.local_dim, self.hbar = blocks, local_dim, hbar
        side = 1.0 / blocks
        ib = np.minimum((self.points[:, 0] / side).astype(int), blocks - 1)
        jb = np.minimum((self.points[:, 1] / side).astype(int), blocks - 1)
        self.sub_of_cell = ib * blocks + jb
        self.n_sub = blocks * blocks
        self.sub_cells = [np.flatnonzero(self.sub_of_cell == i) for i in range(self.n_sub)]
        self.p = self.n_sub * local_dim
        self.coef_sub = np.repeat(np.arange(self.n_sub), local_dim)
        E = np.zeros((self.N, self.p))
        for i, cells in enumerate(self.sub_cells):
            X = (self.points[cells] - side * np.array([ib[cells[0]], jb[cells[0]]])) / side   # -> [0, 1]^2
            axes = [np.unique(X[:, 0]), np.unique(X[:, 1])]
            k = build_kle(X, axes, "sqexp", dict(ell=self.ell / side, sigma2=1.0), energy=0.9999,
                          method="nystrom", nq=self.nq, basis="canonical", r_max=local_dim)
            if k.r != local_dim:
                raise ValueError("local cut at %d splits a tied group (%d modes)" % (local_dim, k.r))
            E[cells, i * local_dim:(i + 1) * local_dim] = k.T
        self.E = E
        self.B = self.Tpinv @ E                     # (r, p)
        self.Tproj = self.T @ self.B                # (N, p)
        # averaging bands
        cuts = side * np.arange(1, blocks)
        dint = np.min(np.concatenate([np.abs(self.points[:, :1] - cuts[None, :]),
                                      np.abs(self.points[:, 1:2] - cuts[None, :])], 1), 1)
        self.band = dint <= hbar + 1e-12
        self.band_idx = np.flatnonzero(self.band)
        D2 = ((self.points[:, None, :] - self.points[None, self.band_idx, :]) ** 2).sum(-1)   # (N, nb)
        W = (D2.T <= hbar ** 2 + 1e-12).astype(float)                                       # (nb, N)
        W /= W.sum(1, keepdims=True)
        self.A_band = W
        pos = {c: j for j, c in enumerate(self.band_idx)}
        self.band_sub = [np.flatnonzero(self.band & (self.sub_of_cell == i)) for i in range(self.n_sub)]
        self.A_sub = [W[[pos[c] for c in b]] for b in self.band_sub]

    def smooth_all(self, Y):
        out = np.array(Y, float, copy=True)
        out[..., self.band_idx] = np.asarray(Y) @ self.A_band.T
        return out

    def smooth_subdomain(self, eta, i, c_sub):
        """History update of subdomain i with its new local coefficients c_sub (local_dim,)."""
        V = eta.copy()
        cells = self.sub_cells[i]
        V[cells] = self.E[cells, i * self.local_dim:(i + 1) * self.local_dim] @ c_sub
        out = V.copy()
        out[self.band_sub[i]] = self.A_sub[i] @ V
        return out

    def field(self, kind, c):
        c = np.asarray(c)
        if kind == "global":
            return c @ self.T.T
        if kind == "raw":
            return c @ self.E.T
        if kind == "proj":
            return c @ self.Tproj.T
        if kind == "smooth":
            return self.smooth_all(c @ self.E.T)
        raise ValueError(kind)

    def coords(self, eta):
        """Common coordinates: L2 projection of a field onto the 64 global modes."""
        return np.asarray(eta) @ self.Tpinv.T


def theta_truth(setup, path=TRUTH_FILE):
    """theta* = T^+ eta*, eta* the 32 x 32 true field of Figure 20 (same cell order as Darcy2D(32))."""
    import os
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    eta = np.load(os.path.join(root, path))["logk_true"].ravel()
    ref = setup if setup.n == 32 else Setup(32, setup.ell, setup.r, setup.nq, msm=False)
    return ref.Tpinv @ eta


class Data:
    def __init__(self, setup, eps=EPS, sigma_r=None, seed=SEED):
        self.S, self.eps, self.seed = setup, eps, seed
        rng = np.random.default_rng(seed)
        rng.standard_normal(setup.r)                                   # keep the noise stream as before
        self.theta_true = theta_truth(setup)
        self.idx = setup.obs
        self.M = len(self.idx)
        xi = rng.standard_normal(self.M)
        self.eta_true = setup.T @ self.theta_true
        self.p_true = setup.phys.solve(np.exp(self.eta_true))
        clean = self.p_true[self.idx]
        self.sigma_p = eps * float(np.linalg.norm(clean)) / np.sqrt(self.M)
        self.d = clean + self.sigma_p * xi
        self.dnorm = float(np.linalg.norm(self.d))
        self.sigma_r = eps / np.sqrt(self.M) if sigma_r is None else sigma_r
        self.w = 1.0 / (self.sigma_r ** 2 * self.dnorm ** 2)
        r2 = float(np.sum((self.d - clean) ** 2))
        self.relerr_truth, self.phi_truth = np.sqrt(r2) / self.dnorm, 0.5 * self.w * r2

    def potential(self, eta):
        p = self.S.phys.solve(np.exp(eta))
        r2 = float(np.sum((self.d - p[self.idx]) ** 2))
        return 0.5 * self.w * r2, np.sqrt(r2) / self.dnorm

    def summary(self):
        return dict(n=self.S.n, ell=self.S.ell, r=self.S.r, kle_energy=self.S.kle.energy, M=self.M, eps=self.eps,
                    sigma_r=float(self.sigma_r), sigma_p=float(self.sigma_p), seed=self.seed, data_norm=self.dnorm,
                    relerr_at_truth=float(self.relerr_truth), phi_at_truth=float(self.phi_truth))


# ---------------------------------------------------------------- sampler
def groups_of(scan, setup, dim, kind):
    """(groups of coordinates, step-size index of each group)."""
    if scan == "all":
        return [np.arange(dim)], [0]
    if scan == "coord":
        return [np.array([j]) for j in range(dim)], [0] * dim
    if scan == "coord64":
        return [np.array([j]) for j in range(dim)], list(range(dim))
    if kind == "global":
        raise ValueError("subdomain scans need a multiscale field")
    g = [np.flatnonzero(setup.coef_sub == i) for i in range(setup.n_sub)]
    if scan == "sub1":
        return g, [0] * len(g)
    if scan == "sub16":
        return g, list(range(len(g)))
    raise ValueError(scan)


def target_of(scan):
    return TARGET_ALL if scan == "all" else TARGET_PART


def _pcn(x, s, rng):
    return np.sqrt(1.0 - s * s) * x + s * rng.standard_normal(np.shape(x))


def init_state(setup, data, kind, scan, seed0, chain, s):
    """Fresh chain from a prior draw.  s: initial (pilot) or frozen (production) step sizes."""
    rng = np.random.default_rng(np.random.SeedSequence([seed0, chain]))
    dim = setup.r if kind == "global" else setup.p
    c = rng.standard_normal(dim)
    eta = setup.field(kind, c)
    phi, rel = data.potential(eta)
    return dict(kind=kind, scan=scan, it=0, c=c, eta=eta, phi=phi, rel=rel, s=np.array(s, float),
                rng=rng.bit_generator.state, ad=None, target=target_of(scan))


def run_segment(setup, data, st, n_iter, n_adapt=0, save_every=50, field_every=1000, s_min=1e-4):
    """Advance a chain state by n_iter iterations (resumable).  Adaptation is on while the chain's global
    iteration is below n_adapt.  Returns (outputs of the segment, new state)."""
    kind, scan = st["kind"], st["scan"]
    dim = len(st["c"])
    groups, sidx = groups_of(scan, setup, dim, kind)
    ng, ns = len(groups), len(st["s"])
    history = kind == "smooth" and scan != "all"
    rng = np.random.Generator(np.random.PCG64())
    rng.bit_generator.state = st["rng"]
    ad = StepAdapter(list(st["s"]), targets=[st.get("target", target_of(scan))] * ns, every=max(100, 50 * ng),
                     s_min=s_min)
    if st["ad"] is not None:
        ad.acc, ad.n, ad.win = (np.array(st["ad"][0]), np.array(st["ad"][1]), st["ad"][2])
    c, eta, phi, rel, it0 = st["c"].copy(), st["eta"].copy(), st["phi"], st["rel"], st["it"]
    sel_sub = [np.flatnonzero(setup.coef_sub == i) for i in range(setup.n_sub)] if history else None
    out = dict(relerr=np.empty(n_iter, np.float32), acc=np.zeros(n_iter, np.uint8),
               grp=np.zeros(n_iter, np.uint16), phi=np.empty(n_iter, np.float32),
               c=[], z=[], s_hist=[], eta=[])
    for k in range(n_iter):
        it = it0 + k
        if it % save_every == 0:
            out["c"].append(c.astype(np.float32))
            out["z"].append((c if kind == "global" else setup.coords(eta)).astype(np.float32))
            out["s_hist"].append(ad.s.astype(np.float32))
        if history and it % field_every == 0:
            out["eta"].append(eta.astype(np.float32))
        g = it % ng
        idx, j = groups[g], sidx[g]
        c_new = c.copy()
        c_new[idx] = _pcn(c[idx], ad.s[j], rng)
        if history:
            i = int(setup.coef_sub[idx[0]])
            eta_new = setup.smooth_subdomain(eta, i, c_new[sel_sub[i]])
        else:
            eta_new = setup.field(kind, c_new)
        phi_new, rel_new = data.potential(eta_new)
        accepted = np.log(rng.random()) < phi - phi_new
        if accepted:
            c, eta, phi, rel = c_new, eta_new, phi_new, rel_new
        ad.record(j, accepted)
        ad.tick(it, n_adapt)
        out["relerr"][k], out["acc"][k], out["grp"][k], out["phi"][k] = rel, accepted, g, phi
    for key in ("c", "z", "s_hist", "eta"):
        out[key] = np.array(out[key], np.float32)
    new = dict(st, it=it0 + n_iter, c=c, eta=eta, phi=phi, rel=rel, s=ad.s.copy(), rng=rng.bit_generator.state,
               ad=(ad.acc.tolist(), ad.n.tolist(), ad.win))
    return out, new
