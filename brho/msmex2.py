"""
Example-2 study: global pCN against projected multiscale sampling (MSM), after Example 2 of Ali, Al-Mamun, Pereira,
Rahunanthan (J. Comput. Phys. 497, 2024), with the changes agreed on 2026-12-03 (docs/ex2_msm_experiment.md).

Problem.  Dirichlet Darcy slab on the unit square, 32 x 32 cells (p = 1 left, p = 0 right, no flow top and bottom),
solved with the banded Cholesky option of brho.fv.Permeameter (solver="banded").  log kappa = T theta,
theta ~ N(0, I_64), squared-exponential kernel with sigma^2 = 1 and per-axis correlation lengths (L_x, L_y) =
(0.2, 0.06).  T is the repo's 2D Nystrom KLE in the canonical basis (brho.kle.build_kle, method "nystrom"),
eigenpairs from an NQ x NQ Gauss-Legendre rule (NQ = 48; the 64 eigenvalues agree with NQ = 32 to 5 digits, NQ = 16 is
under-resolved for L_y = 0.06), truncated at r = 64 by r_max (the builder refuses a cut that splits a tied group).

Data.  Pressure at the 512 checkerboard cells.  theta* = default_rng(SEED).standard_normal(64) with SEED = 2029, and the
noise vector is the next 512 standard normals of the same stream: d = p*(obs) + sigma_p xi, sigma_p = eps ||p*_obs|| /
sqrt(512), eps = 0.001.  Relative-error likelihood Phi = ||d - O p||^2 / (2 eps^2 ||d||^2) (the gridstudy / MSM
convention, so the noise is at the scale of the likelihood).

MSM field (projection approach of brho/msmpaper.py, field "proj").  The unit square is split into b x b subdomains
(b = 2: 16 local modes each, b = 4: 4 local modes each; p = 64 local coefficients in both).  In each subdomain the
kernel restricted to its cell centres is diagonalised (discrete KLE in block-relative coordinates, canonical basis
inside a tied group at the cut) and the zero-extended local modes sqrt(mu_j) psi_j form the columns of E (N x p).
The field is the L2 projection of E c onto the global KLE: theta = B c with B = T^+ E, log kappa = T theta.  B is
rank-deficient (reported by the pre-run checks); it is NOT whitened (decision of 2026-12-03).

Arms (ARMS).  One forward solve per iteration, likelihood-only pCN acceptance, cyclic scan, ONE step size beta per
arm (shared by all groups of the scan):
    ga    global theta, all 64 at once          target AR 25%   (also the reference posterior)
    g1    global theta, one entry at a time     target AR 50%   (eigenvalue order)
    m2_1  2 x 2 MSM, one local coefficient      target AR 50%   (subdomain-major, eigenvalue order inside)
    m4_1  4 x 4 MSM, one local coefficient      target AR 50%
    m2_s  2 x 2 MSM, one subdomain (16 coeffs)  target AR 50%   (subdomains in order)
    m4_s  4 x 4 MSM, one subdomain (4 coeffs)   target AR 50%
    m2_a  2 x 2 MSM, all 64 local coefficients  target AR 25%   (same target as m2_1 / m2_s: isolates the scan)
    m4_a  4 x 4 MSM, all 64 local coefficients  target AR 25%   (same target as m4_1 / m4_s)

Protocol.  warmup(): chains from prior draws (seed stream [seed0, chain, 0]) adapt beta with StepAdapter toward the
target; the arm's beta is the median over chains of each chain's geometric-mean step over the last 30% of the warm-up.
Production (Chain): fresh prior draws (stream [seed0, chain, 1]), beta frozen, run in segments that can be extended
later: the chain's full state (c, Phi, relative error, iteration, RNG state) is checkpointed after every segment, and a
continued run is bit-identical to one run straight through.
"""
import json
import os

import numpy as np

from .kle import build_kle, canonical_basis
from .physics2d import Darcy2D
from .samplers import StepAdapter

N_GRID, ELL, R, NQ = 32, (0.2, 0.06), 64, 48
EPS, SEED = 0.001, 2029
LOCAL_DIM = {2: 16, 4: 4}
KLE_ENERGY = 0.9999          # only sets how many modes the builder computes; r_max keeps the first R
RANK_TAU = 1e-10

ARMS = {
    "ga":   dict(field="global", blocks=1, scan="all",       target=0.25, s0=0.1, label="global pCN, all 64 at once"),
    "g1":   dict(field="global", blocks=1, scan="coord",     target=0.50, s0=0.5, label="global pCN, one theta at a time"),
    "m2_a": dict(field="proj",   blocks=2, scan="all",       target=0.25, s0=0.1, label="MSM 2x2, all 64 at once"),
    "m4_a": dict(field="proj",   blocks=4, scan="all",       target=0.25, s0=0.1, label="MSM 4x4, all 64 at once"),
    "m2_1": dict(field="proj",   blocks=2, scan="coord",     target=0.50, s0=0.5, label="MSM 2x2, one coefficient at a time"),
    "m4_1": dict(field="proj",   blocks=4, scan="coord",     target=0.50, s0=0.5, label="MSM 4x4, one coefficient at a time"),
    "m2_s": dict(field="proj",   blocks=2, scan="subdomain", target=0.50, s0=0.3, label="MSM 2x2, one subdomain at a time"),
    "m4_s": dict(field="proj",   blocks=4, scan="subdomain", target=0.50, s0=0.3, label="MSM 4x4, one subdomain at a time"),
    # global pCN in blocks of consecutive theta (eigenvalue order), cycled; block = the MSM local dimension
    # (16 for 2x2, 4 for 4x4), the global counterpart of the one-subdomain-at-a-time arms (added 2026-12-07)
    "gb16": dict(field="global", blocks=1, scan="block", bsize=16, target=0.50, s0=0.3,
                 label="global pCN, 16 theta at a time"),
    "gb4":  dict(field="global", blocks=1, scan="block", bsize=4,  target=0.50, s0=0.3,
                 label="global pCN, 4 theta at a time"),
}
ARMS_ORIGINAL = ["ga", "g1", "m2_a", "m4_a", "m2_1", "m4_1", "m2_s", "m4_s"]


# ===================================================================== problem
class GlobalSetup:
    """Grid, banded forward solver and the r-mode global Nystrom KLE."""

    def __init__(self, n=N_GRID, ell=ELL, r=R, nq=NQ, solver="banded"):
        self.n, self.ell, self.r, self.nq = n, tuple(ell), r, nq
        self.phys = Darcy2D(n, bc="dirichlet", solver=solver)
        kle = build_kle(self.phys.points, self.phys.axes, "sqexp", dict(ell=list(ell), sigma2=1.0),
                        energy=KLE_ENERGY, method="nystrom", nq=nq, basis="canonical", r_max=r)
        if kle.r != r:
            raise ValueError("a cut at %d modes would split a degenerate group (the KLE has %d)" % (r, kle.r))
        self.T = np.asarray(kle.T)
        self.lam = np.asarray(kle.lam)
        self.energy = float(self.lam.sum() / kle.total)
        self.points = np.asarray(self.phys.points)
        self.N = self.T.shape[0]
        self.Tpinv = np.linalg.pinv(self.T)

    def solve(self, logk):
        return self.phys.solve(np.exp(logk))


class MsmBasis:
    """Local KLEs on a b x b partition and the projection B = T^+ E onto the global KLE."""

    def __init__(self, G, blocks, local_dim):
        self.blocks, self.local_dim = blocks, local_dim
        side = 1.0 / blocks
        ib = np.minimum((G.points[:, 0] / side).astype(int), blocks - 1)
        jb = np.minimum((G.points[:, 1] / side).astype(int), blocks - 1)
        self.sub_of_cell = ib * blocks + jb
        self.n_sub = blocks * blocks
        self.sub_cells = [np.flatnonzero(self.sub_of_cell == i) for i in range(self.n_sub)]
        self.p = self.n_sub * local_dim
        self.coef_sub = np.repeat(np.arange(self.n_sub), local_dim)
        ell = np.asarray(G.ell, float)
        E = np.zeros((G.N, self.p))
        self.local_energy, self.tie_at_cut = [], []
        for i, cells in enumerate(self.sub_cells):
            X = G.points[cells] - G.points[cells].min(0)
            D2 = (((X[:, None, :] - X[None, :, :]) / ell) ** 2).sum(-1)
            lam, U = np.linalg.eigh(np.exp(-0.5 * D2))
            lam, U = np.clip(lam[::-1], 0, None), U[:, ::-1]
            top = local_dim
            while top < len(lam) and abs(lam[top] - lam[top - 1]) <= 1e-9 * lam[top - 1]:
                top += 1
            Uc = canonical_basis(lam[:top], U[:, :top], np.ones(len(cells)), X)
            self.tie_at_cut.append(top > local_dim)
            self.local_energy.append(float(lam[:local_dim].sum() / lam.sum()))
            E[cells, i * local_dim:(i + 1) * local_dim] = Uc[:, :local_dim] * np.sqrt(lam[:local_dim])
        self.E = E
        self.B = G.Tpinv @ E                                  # (r, p): theta = B c
        d, V = np.linalg.eigh(self.B @ self.B.T)              # Sigma_ms = B B^T
        d, V = d[::-1], V[:, ::-1]
        self.sigma_ms_eig = d
        self.rank = int(np.sum(d > RANK_TAU * d[0]))
        self.V_plus = V[:, :self.rank]                        # range coordinates for MPSRF: V_+^T theta

    def theta(self, c):
        return np.asarray(c) @ self.B.T


class Ex2Data:
    def __init__(self, G, eps=EPS, seed=SEED, lik_scale=1.0):
        # lik_scale multiplies the likelihood precision w; the data (truth, noise) do not change with it.
        self.G, self.eps, self.seed, self.lik_scale = G, eps, seed, float(lik_scale)
        rng = np.random.default_rng(seed)
        self.theta_true = rng.standard_normal(G.r)
        self.idx = np.flatnonzero(G.phys.obs_mask)
        self.n_obs = len(self.idx)
        xi = rng.standard_normal(self.n_obs)
        self.logk_true = G.T @ self.theta_true
        self.p_true = G.solve(self.logk_true)
        clean = self.p_true[self.idx]
        self.sigma_p = eps * float(np.linalg.norm(clean)) / np.sqrt(self.n_obs)
        self.d = clean + self.sigma_p * xi
        self.dnorm = float(np.linalg.norm(self.d))
        self.w = self.lik_scale / (eps ** 2 * self.dnorm ** 2)
        r2 = float(np.sum((self.d - clean) ** 2))
        self.relerr_truth = np.sqrt(r2) / self.dnorm
        self.phi_truth = 0.5 * self.w * r2

    def potential(self, logk):
        """(Phi, relative error ||d - O p|| / ||d||) of a log-permeability field."""
        p = self.G.solve(logk)
        r2 = float(np.sum((self.d - p[self.idx]) ** 2))
        return 0.5 * self.w * r2, np.sqrt(r2) / self.dnorm

    def summary(self):
        return dict(n=self.G.n, ell=list(self.G.ell), r=self.G.r, nq=self.G.nq, kle_energy=self.G.energy,
                    n_obs=self.n_obs, eps=self.eps, seed=self.seed, lik_scale=self.lik_scale, sigma_p=float(self.sigma_p),
                    likelihood_weight=float(self.w), data_norm=self.dnorm,
                    relerr_at_truth=float(self.relerr_truth), phi_at_truth=float(self.phi_truth))


class Arm:
    """Everything a chain of one arm needs: state dimension, map state -> theta, scan groups."""

    def __init__(self, name, G, basis=None):
        self.name, self.spec, self.G = name, ARMS[name], G
        if self.spec["field"] == "global":
            self.basis, self.d = None, G.r
            if self.spec["scan"] == "all":
                self.groups = [np.arange(G.r)]
            elif self.spec["scan"] == "coord":
                self.groups = [np.array([j]) for j in range(G.r)]
            elif self.spec["scan"] == "block":           # consecutive blocks of theta, eigenvalue order
                bs = self.spec["bsize"]
                self.groups = [np.arange(j, min(j + bs, G.r)) for j in range(0, G.r, bs)]
            else:
                raise ValueError(self.spec["scan"])
        else:
            b = self.spec["blocks"]
            self.basis = basis if basis is not None else MsmBasis(G, b, LOCAL_DIM[b])
            self.d = self.basis.p
            if self.spec["scan"] == "all":
                self.groups = [np.arange(self.d)]
            elif self.spec["scan"] == "coord":          # subdomain-major, eigenvalue order inside a subdomain
                self.groups = [np.array([j]) for j in range(self.d)]
            elif self.spec["scan"] == "subdomain":
                self.groups = [np.flatnonzero(self.basis.coef_sub == i) for i in range(self.basis.n_sub)]
            else:
                raise ValueError(self.spec["scan"])
        self.ng = len(self.groups)
        self.target = self.spec["target"]

    def theta(self, c):
        return c if self.basis is None else self.basis.theta(c)

    def logk(self, c):
        return self.G.T @ self.theta(c)

    def range_coords(self, theta):
        """Coordinates for the MPSRF on theta: theta itself (global arms), V_+^T theta (MSM arms)."""
        return theta if self.basis is None else np.asarray(theta) @ self.basis.V_plus


def _pcn(x, s, rng):
    return np.sqrt(1.0 - s * s) * x + s * rng.standard_normal(np.shape(x))


# ===================================================================== warm-up
def warmup_chain(arm, data, seed0, chain, n_warm, s0=None, s_min=1e-4, prior=False):
    """Adapt one step size (shared by all groups) toward the arm's target from a prior draw.
    Returns s_hist (step after every adaptation window), acc (n_warm,), relerr (n_warm,)."""
    rng = np.random.default_rng(np.random.SeedSequence([seed0, chain, 0]))
    every = max(100, arm.ng)
    ad = StepAdapter([arm.spec["s0"] if s0 is None else s0], targets=[arm.target], every=every, s_min=s_min)
    c = rng.standard_normal(arm.d)
    phi, rel = (0.0, 0.0) if prior else data.potential(arm.logk(c))
    s_hist, acc, rels = [], np.zeros(n_warm, np.uint8), np.empty(n_warm, np.float32)
    for it in range(n_warm):
        idx = arm.groups[it % arm.ng]
        c_new = c.copy()
        c_new[idx] = _pcn(c[idx], ad.s[0], rng)
        if prior:
            phi_new, rel_new, ok = 0.0, 0.0, True
        else:
            phi_new, rel_new = data.potential(arm.logk(c_new))
            ok = np.log(rng.random()) < phi - phi_new
        if ok:
            c, phi, rel = c_new, phi_new, rel_new
        ad.record(0, ok)
        ad.tick(it, n_warm)
        if (it + 1) % every == 0:
            s_hist.append(ad.s[0])
        acc[it], rels[it] = ok, rel
    return dict(s_hist=np.asarray(s_hist, float), acc=acc, relerr=rels)


def frozen_step(s_hists, last_frac=0.3):
    """The arm's beta: median over chains of each chain's geometric-mean step over the last `last_frac` of warm-up."""
    per_chain = []
    for s in s_hists:
        k = max(1, int(round(last_frac * len(s))))
        per_chain.append(float(np.exp(np.mean(np.log(s[-k:])))))
    return float(np.median(per_chain)), per_chain


# ===================================================================== production (extendable)
class Chain:
    """One production chain with a frozen step, run in segments and checkpointed in `cdir`:
        state.npz         c, phi, rel, it, rng state (JSON), beta
        seg_00000.npz ... per segment: it0, relerr / acc / phi (per iteration), theta (and c for MSM arms) at the
                          iterations it0, it0 + save_every, ... (the state BEFORE that iteration's proposal)
    Segments have lengths that are multiples of save_every, so the save grid is the same whatever the segmenting."""

    def __init__(self, arm, data, cdir, seed0, chain, beta, save_every=50):
        self.arm, self.data, self.cdir = arm, data, cdir
        self.save_every, self.beta = save_every, float(beta)
        os.makedirs(cdir, exist_ok=True)
        sp = os.path.join(cdir, "state.npz")
        if os.path.exists(sp):
            S = np.load(sp, allow_pickle=False)
            if abs(float(S["beta"]) - self.beta) > 1e-15 or int(S["save_every"]) != save_every:
                raise ValueError(f"{cdir}: checkpoint has beta {float(S['beta'])}, save_every {int(S['save_every'])}; "
                                 f"asked for {self.beta}, {save_every}")
            self.c, self.phi, self.rel = S["c"].astype(float), float(S["phi"]), float(S["rel"])
            self.it, self.seg = int(S["it"]), int(S["seg"])
            self.rng = np.random.default_rng()
            self.rng.bit_generator.state = json.loads(str(S["rng"]))
        else:
            self.rng = np.random.default_rng(np.random.SeedSequence([seed0, chain, 1]))
            self.c = self.rng.standard_normal(arm.d)
            self.phi, self.rel = data.potential(arm.logk(self.c))
            self.it, self.seg = 0, 0

    def _checkpoint(self):
        tmp = os.path.join(self.cdir, "state.tmp.npz")
        np.savez(tmp, c=self.c, phi=self.phi, rel=self.rel, it=self.it, seg=self.seg, beta=self.beta,
                 save_every=self.save_every, rng=json.dumps(self.rng.bit_generator.state))
        os.replace(tmp, os.path.join(self.cdir, "state.npz"))

    def run_to(self, n_total, seg_len=20000):
        """Advance the chain to iteration n_total (no-op if it is already there)."""
        se, arm, data, s = self.save_every, self.arm, self.data, self.beta
        if n_total % se or seg_len % se:
            raise ValueError("n_total and seg_len must be multiples of save_every")
        while self.it < n_total:
            n = min(seg_len, n_total - self.it)
            it0 = self.it
            out = dict(relerr=np.empty(n, np.float32), acc=np.zeros(n, np.uint8), phi=np.empty(n, np.float32),
                       theta=np.empty((n // se, arm.G.r), np.float32))
            if arm.basis is not None:
                out["c"] = np.empty((n // se, arm.d), np.float32)
            c, phi, rel, rng = self.c, self.phi, self.rel, self.rng
            for k in range(n):
                it = it0 + k
                if it % se == 0:
                    out["theta"][k // se] = arm.theta(c)
                    if "c" in out:
                        out["c"][k // se] = c
                idx = arm.groups[it % arm.ng]
                c_new = c.copy()
                c_new[idx] = _pcn(c[idx], s, rng)
                phi_new, rel_new = data.potential(arm.logk(c_new))
                if np.log(rng.random()) < phi - phi_new:
                    c, phi, rel = c_new, phi_new, rel_new
                    out["acc"][k] = 1
                out["relerr"][k], out["phi"][k] = rel, phi
            self.c, self.phi, self.rel = c, phi, rel
            np.savez(os.path.join(self.cdir, "seg_%05d.npz" % self.seg), it0=it0, **out)
            self.it, self.seg = it0 + n, self.seg + 1
            self._checkpoint()
        return self.it


def load_chain(cdir, n_max=None):
    """Concatenate the segments of one chain (up to iteration n_max)."""
    segs = sorted(f for f in os.listdir(cdir) if f.startswith("seg_"))
    parts = [dict(np.load(os.path.join(cdir, f))) for f in segs]
    out = {}
    for k in parts[0]:
        if k != "it0":
            out[k] = np.concatenate([p[k] for p in parts])
    if n_max is not None:
        se = len(out["relerr"]) // len(out["theta"])
        for k in ("relerr", "acc", "phi"):
            out[k] = out[k][:n_max]
        for k in ("theta", "c"):
            if k in out:
                out[k] = out[k][:n_max // se]
    return out
