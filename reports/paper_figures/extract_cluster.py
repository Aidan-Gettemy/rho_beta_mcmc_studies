"""Run ONCE on the cluster, where the raw chain checkpoints live: writes the compact data that the paper
figures need into paper_figures/data/, so every figure can afterwards be rebuilt anywhere from the repo.

The chain files (results/<exp>/chain*.npz) are git-ignored; this script reduces them to summaries
(pointwise field quantiles, posterior predictive quantiles, the kept samples of a handful of scalars, KDE
samples), each well under a few MB. No PDE solves.

    cd rho_beta_mcmc_studies
    python reports/paper_figures/extract_cluster.py              # all of it
    python reports/paper_figures/extract_cluster.py --only field_e4 ppc

    then: git add paper_figures/data/*.npz && git commit && git push

Inputs (defaults are the paper's runs; the folders must contain the chain checkpoints):
  --e1-root runs/cluster_kle         --e1-exp e1_blocked         naive block-pCN (E1)
  --e4-root runs/cluster_kle_sig2e3  --e4-exp e4_sampler_ab      curve sampler, moves A+B (E4)

Outputs (paper_figures/data/), and the figure each feeds:
  e4_ppc.npz          fig_ppc            (Fig. 5)   observed pressures, posterior-predictive mean and 5/95%,
                                                    sigma_p, predicted K_eff samples, K*, true K_eff
  e4_posteriors.npz   fig_posteriors     (Fig. 6)   kept rho, beta, level samples; rho prior; truths
  field_e1.npz        fig_field          (Fig. 7)   true log K, posterior mean / sd / 5% / 95% of log K,
  field_e4.npz                                      grid size, x of cell centres, slice row, coverage
  e4_beta_upgrade.npz fig_beta_upgrade   (Fig. 13b) log beta on the curve and after the level split,
                                                    importance weights, rho, curve +-2s band, summaries
  e1_plane.npz        fig_e1_plane       (Fig. 14a) per-chain post-adaptation (beta, rho), last states
  rho_beta_joint.npz  fig_rho_beta_joint (Fig. 14b) KDE and scatter resamples of (rho, log beta) for both
                                                    samplers (same seeds as plot_rho_beta_joint.py),
                                                    curve band, corr / sd summaries
"""
import argparse
import json
import os
import sys

# Self-contained: needs only the brho package (no reports/_common.py). Cap BLAS threads before NumPy loads
# (unset, OpenBLAS starts one thread per core and can fail on a login node's memory limit).
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
for _p in (HERE, REPO):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import paper_style as S  # noqa: E402
import numpy as np  # noqa: E402

from brho import config as C, io  # noqa: E402
from brho.problem import Problem  # noqa: E402
from brho.truth import Synthetic  # noqa: E402
from brho import diagnostics as D  # noqa: E402
from brho import plotting as P  # noqa: E402
from brho.curve import BetaCurve  # noqa: E402
from brho.beta_upgrade import constant_coords, level_swap, summarize  # noqa: E402

ALL = ("ppc", "posteriors", "field_e1", "field_e4", "beta_upgrade", "e1_plane", "joint")


def load_problem(exp):
    """The Problem exactly as the run saw it (same as reports/_common.load_problem)."""
    man = io.read_manifest(exp)
    pc = C.from_dict(C.ProblemConfig, man["configs"]["ProblemConfig"])
    d = io.results_dir(exp)
    if os.path.exists(os.path.join(d, "kle.npz")):
        return Problem(pc, frozen=d), man
    prob = Problem(pc)
    saved = Synthetic.load(os.path.join(d, "truth.npz"))
    rel = abs(saved.keff_obs / prob.syn.keff_obs - 1)
    assert rel < 1e-9, f"truth mismatch ({rel:.1e}): manifest and data disagree"
    prob.syn = saved
    return prob, man


def with_root(root, fn):
    old = os.environ.get("BRHO_ROOT")
    os.environ["BRHO_ROOT"] = os.path.abspath(root)
    try:
        return fn()
    finally:
        if old is None:
            os.environ.pop("BRHO_ROOT", None)
        else:
            os.environ["BRHO_ROOT"] = old


def out(name, **arrays):
    os.makedirs(S.DATA, exist_ok=True)
    p = os.path.join(S.DATA, name)
    np.savez_compressed(p, **arrays)
    print(f"wrote {os.path.relpath(p, S.REPO)} ({os.path.getsize(p) / 1e6:.2f} MB)")


def chains_or_die(exp):
    paths = io.chain_files(io.results_dir(exp))
    if not paths:
        raise SystemExit(f"{exp}: no chain files in {io.results_dir(exp)} -- run this where the chains are")
    return paths


# ------------------------------------------------------------------ E4 (curve sampler)
def load_e4(exp):
    from brho.samplers import load_chains
    prob, man = load_problem(exp)
    ch = load_chains(chains_or_die(exp))
    curve = BetaCurve.load(os.path.join(io.results_dir(exp), "curve.npz"))
    scfg = C.from_dict(C.SamplerConfig, man["configs"]["SamplerConfig"])
    return prob, man, ch, curve, scfg


def e4_all(exp, which, seed):
    prob, man, ch, curve, scfg = load_e4(exp)
    syn, kle, n, r = prob.syn, prob.kle, prob.pc.n, prob.r
    rho_s, beta_s = ch["kept_rho"].ravel(), ch["kept_beta"].ravel()
    th_s = ch["kept_theta"].reshape(-1, r)

    if "posteriors" in which:                                  # as report_sampler.py
        level_s = np.log(beta_s) + rho_s * kle.spatial_mean(th_s)
        out("e4_posteriors.npz", rho=rho_s, beta=beta_s, level=level_s,
            mu_rho=scfg.mu_rho, s_rho=scfg.s_rho, rho_max=curve.rho_max,
            rho_true=syn.rho_true, beta_true=syn.beta_true, level_true=syn.level_true,
            n_chains=ch["kept_rho"].shape[0])

    if "ppc" in which:                                         # as report_sampler.py
        pobs = ch["kept_pobs"].reshape(-1, syn.n_obs)
        if not np.isfinite(pobs).all():
            raise SystemExit("kept_pobs has non-finite entries; PPC skipped")
        pm = pobs.mean(0)
        plo, phi = np.percentile(pobs, [5, 95], 0)
        out("e4_ppc.npz", d_p=syn.d_p, p_mean=pm, p_lo=plo, p_hi=phi, sigma_p=syn.sigma_p,
            keff=ch["kept_keff"].ravel(), keff_obs=syn.keff_obs, keff_true=syn.keff_true,
            use_keff_term=bool(scfg.use_keff_term))

    if "field_e4" in which:
        fs = D.logK_summaries(np.log(beta_s), rho_s, th_s, kle, syn.logK_true)
        save_field("field_e4.npz", prob, syn, fs, len(rho_s))

    if "beta_upgrade" in which:                                # as report_beta_upgrade.py
        Kstar, sig_e2 = syn.keff_obs, syn.sigma_e ** 2
        m = np.log(beta_s)
        s = np.sqrt(np.array([curve.log_scatter(x) for x in rho_s]) ** 2 + sig_e2)
        c, _ = constant_coords(kle.T)
        up = level_swap(th_s, rho_s, c, m, s, np.random.default_rng(seed))
        xx = np.linspace(max(0.05, rho_s.min() * 0.8), rho_s.max() * 1.2, 200)
        mm = np.log([curve.beta_bar(x, Kstar) for x in xx])
        ss = np.sqrt(np.array([curve.log_scatter(x) for x in xx]) ** 2 + sig_e2)
        bh = summarize(beta_s, syn.beta_true)
        bu = summarize(np.exp(up["lb"]), syn.beta_true, w=up["w"])
        out("e4_beta_upgrade.npz", rho=rho_s, lb_hard=m, lb_up=up["lb"], w=up["w"],
            band_rho=xx, band_m=mm, band_s=ss, rho_true=syn.rho_true, beta_true=syn.beta_true,
            ess_fraction=up["ess"] / len(rho_s),
            summary=json.dumps(dict(beta_hard=bh, beta_upgraded=bu)))


def save_field(name, prob, syn, fs, n_samples):
    n = prob.pc.n
    out(name, n=n, xc=prob.phys.xc, jr=P.slice_row(n), truth=syn.logK_true,
        mean=fs["mean"], sd=fs["sd"], lo=fs["lo"], hi=fs["hi"], coverage=fs["coverage"],
        n_samples=n_samples)


# ------------------------------------------------------------------ E1 (naive block-pCN)
def e1_field(exp):                                             # as report_e1_vs_e4.e1_field
    prob, man = load_problem(exp)
    cfg = C.from_dict(C.NaiveConfig, man["configs"]["NaiveConfig"])
    LB, RH, TH = [], [], []
    for p in chains_or_die(exp):
        with np.load(p) as z:
            keep = np.asarray(z["kept_it"]) >= cfg.n_burn
            LB.append(np.asarray(z["kept_logbeta"], float)[keep])
            RH.append(np.asarray(z["kept_rho"], float)[keep])
            TH.append(np.asarray(z["kept_theta"], float).reshape(len(keep), -1)[keep])
    lb, rh, th = np.concatenate(LB), np.concatenate(RH), np.concatenate(TH)
    fs = D.logK_summaries(lb, rh, th, prob.kle, prob.syn.logK_true)
    save_field("field_e1.npz", prob, prob.syn, fs, len(rh))


def e1_plane(exp):                                             # as report_e1.py, fig_e1_plane
    from brho.naive import load_chains
    prob, man = load_problem(exp)
    cfg = C.from_dict(C.NaiveConfig, man["configs"]["NaiveConfig"])
    ch = load_chains(chains_or_die(exp))
    L = ch["n_common"]
    nb = min(cfg.n_burn, L - 1)
    step = max(1, (L - nb) // 400)
    beta, rho = np.exp(ch["logbeta"]), ch["rho"]
    out("e1_plane.npz", beta=beta[:, nb::step], rho=rho[:, nb::step], beta_last=beta[:, -1],
        rho_last=rho[:, -1], beta_true=prob.syn.beta_true, rho_true=prob.syn.rho_true,
        burn=nb, step=step, iterations=L)


# ------------------------------------------------------------------ joint (both)
# Same loaders, resampling and summaries as reports/plot_rho_beta_joint.py (copied so this script stands alone).
def joint_e1(exp, stride):
    """Pooled post-burn-in (rho, log beta) from E1's per-iteration traces."""
    man = io.read_manifest(exp)
    cfg = C.from_dict(C.NaiveConfig, man["configs"]["NaiveConfig"])
    RH, LB, L = [], [], None
    for p in chains_or_die(exp):
        with np.load(p) as z:
            n = int(z["it"])
            L = n if L is None else min(L, n)
            RH.append(np.asarray(z["rho"][:n], float)); LB.append(np.asarray(z["logbeta"][:n], float))
    nb = min(int(cfg.n_burn), L - 1)
    return (np.concatenate([x[nb:L:stride] for x in RH]), np.concatenate([x[nb:L:stride] for x in LB]))


def joint_e4(exp, seed):
    """Curve-sampler samples expanded by the level split (weighted), and the curve band."""
    prob, man = load_problem(exp)
    syn, kle, r = prob.syn, prob.kle, prob.r
    curve = BetaCurve.load(os.path.join(io.results_dir(exp), "curve.npz"))
    TH, RH, BH = [], [], []
    for p in chains_or_die(exp):
        with np.load(p) as z:
            rho = z["kept_rho"].ravel()
            RH.append(rho); TH.append(z["kept_theta"].reshape(len(rho), r)); BH.append(z["kept_beta"].ravel())
    theta, rho, beta_h = np.concatenate(TH), np.concatenate(RH), np.concatenate(BH)
    m = np.log(beta_h)
    s = np.sqrt(np.array([curve.log_scatter(x) for x in rho]) ** 2 + syn.sigma_e ** 2)
    c, _ = constant_coords(kle.T)
    up = level_swap(theta, rho, c, m, s, np.random.default_rng(seed), return_theta=False)
    grid = np.linspace(max(rho.min() * 0.8, curve.rhos.min()), min(rho.max() * 1.2, curve.rho_max), 200)
    band_m = np.log(curve.beta_bar(grid, syn.keff_obs))
    band_s = np.sqrt(np.array([curve.log_scatter(x) for x in grid]) ** 2 + syn.sigma_e ** 2)
    return rho, up["lb"], up["w"], (grid, band_m, band_s), syn.rho_true, syn.beta_true


def resample(x, y, w, n, rng):
    if w is None:
        idx = rng.choice(len(x), size=min(n, len(x)), replace=False)
    else:
        idx = rng.choice(len(x), size=n, replace=True, p=w)
    return x[idx], y[idx]


def corr_sd(rho, lb, w=None):
    ww = np.full(len(rho), 1 / len(rho)) if w is None else w
    lr = np.log(rho)
    mr, ml = ww @ lr, ww @ lb
    cov = ww @ ((lr - mr) * (lb - ml))
    return float(cov / np.sqrt((ww @ (lr - mr) ** 2) * (ww @ (lb - ml) ** 2))), float(np.sqrt(ww @ (lb - ml) ** 2))


def joint(a):
    rng = np.random.default_rng(a.seed)
    r1, l1 = with_root(a.e1_root, lambda: joint_e1(a.e1_exp, a.stride))
    r4, l4, w4, (cg, cm, cs), rt, bt = with_root(a.e4_root, lambda: joint_e4(a.e4_exp, a.seed))
    res = {}
    for tag, rho, lb, w in (("e1", r1, l1, None), ("e4", r4, l4, w4)):
        kx, ky = resample(rho, lb, w, a.n_kde, rng)
        sx, sy = resample(rho, lb, w, a.n_scatter, rng)
        corr, sd = corr_sd(rho, lb, w)
        res.update({f"{tag}_kde_rho": kx, f"{tag}_kde_lb": ky, f"{tag}_sc_rho": sx, f"{tag}_sc_lb": sy,
                    f"{tag}_corr": corr, f"{tag}_sd_lb": sd})
    out("rho_beta_joint.npz", band_rho=cg, band_m=cm, band_s=cs, rho_true=rt, beta_true=bt, **res)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--e1-root", default=os.path.join(S.REPO, "runs", "cluster_kle"))
    ap.add_argument("--e1-exp", default="e1_blocked")
    ap.add_argument("--e4-root", default=os.path.join(S.REPO, "runs", "cluster_kle_sig2e3"))
    ap.add_argument("--e4-exp", default="e4_sampler_ab")
    ap.add_argument("--only", nargs="+", choices=ALL, default=list(ALL))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stride", type=int, default=10, help="E1: pool every n-th iteration (joint)")
    ap.add_argument("--n-kde", type=int, default=20000)
    ap.add_argument("--n-scatter", type=int, default=4000)
    a = ap.parse_args()
    which = set(a.only)

    e4_parts = which & {"ppc", "posteriors", "field_e4", "beta_upgrade"}
    if e4_parts:
        with_root(a.e4_root, lambda: e4_all(a.e4_exp, e4_parts, a.seed))
    if "field_e1" in which:
        with_root(a.e1_root, lambda: e1_field(a.e1_exp))
    if "e1_plane" in which:
        with_root(a.e1_root, lambda: e1_plane(a.e1_exp))
    if "joint" in which:
        joint(a)


if __name__ == "__main__":
    main()
