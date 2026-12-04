"""Integrated autocorrelation time (IACT) and effective sample size of saved chains, per block for the DD runs.

Method (the benchmark-paper approach of the MATLAB script, memory-safe):
  x_t^(m) in R^n: saved states of chain m after burn-in, spaced D = save_every * extra-thin iterations apart.
  C_m(k) = 1/(N-k) sum_t (x_{t+k} - xbar_m)(x_t - xbar_m)^T          (unbiased, k = 0..K)
  C(k)   = mean over the M chains                                      (one chain at a time, lags 0..K only)
  Gamma_s = D [ C(0) + sum_{k=1..s} (C(k) + C(k)^T) ]                 (iterations)
  tau(s)  = largest generalised eigenvalue of  Gamma_s v = lambda C(0) v   (the slowest linear functional)
  window s* = smallest s on a geometric grid with s >= c * tau(s) / D     (Sokal; default c = 5)
  ESS = M * N * D / tau(s*).
Lags come from the FFT of one centred chain at a time (zero-padded to >= 2N-1), or from direct matrix products when K is small.
Thinning and burn-in are read from the run's summary.json (save_every, burn): states are stored at iterations 0, D, 2D, ...
DD runs: one tau per block (blocks are independent given the interface); the largest block tau bounds every assembled functional.
tau_heldout: the slowest direction is found on half of the chains and its tau measured on the other half (and the reverse):
the largest eigenvalue over n directions is biased upwards when n is large against M N / tau (n = 64, M = 64: about +50%), the held-out
value is not (it is a lower bound of the worst-direction tau).
Flags: window_reached (s* found within K), resolved (tau > 2 D: otherwise the saved spacing floors the estimate and tau is an
upper bound), long_enough (N D / tau >= 50: otherwise tau is a lower bound).
Usage: python experiments/iact_ess.py RUN_DIR [--blocks | --key theta|c] [--extra-thin Q] [--max-lag K] [--c 5]"""
import argparse
import json
import os
import numpy as np
from scipy import fft as sfft
from scipy import linalg as sla


def autocov_chains(chains, K, method="auto", block=8):
    """Mean over chains of the unbiased autocovariance matrices at lags 0..K: array (K+1, n, n).
    chains: (M, N, n).  One chain at a time, so memory is O(n L + n^2 K) with no factor M."""
    M, N, n = chains.shape
    K = min(K, N - 2)
    L = sfft.next_fast_len(2 * N - 1)
    use_direct = (method == "direct") or (method == "auto" and K * N < 20 * L * np.log2(L))
    C = np.zeros((K + 1, n, n))
    scale = 1.0 / (N - np.arange(K + 1))
    for m in range(M):
        x = chains[m].astype(np.float64)
        x = x - x.mean(0)
        if use_direct:
            for k in range(K + 1):
                C[k] += (x[k:].T @ x[:N - k]) * scale[k]
        else:
            F = sfft.rfft(x, L, axis=0)                                  # (L/2+1, n)
            for a0 in range(0, n, block):
                S = F[:, a0:a0 + block, None] * np.conj(F[:, None, :])    # (L/2+1, b, n): cross-spectra of rows a0.. with all columns
                R = sfft.irfft(S, L, axis=0)[:K + 1]                      # lag k: sum_t x_a(t+k) x_b(t)
                C[:, a0:a0 + block, :] += R * scale[:, None, None]
    return C / M


def tau_curve(C, D, grid):
    """tau(s) for s in grid: largest generalised eigenvalue of (Gamma_s, C(0)) (iterations)."""
    B = C[1:] + np.swapaxes(C[1:], 1, 2)
    cum = np.concatenate([np.zeros((1,) + C.shape[1:]), np.cumsum(B, axis=0)])        # cum[s] = sum_{k=1..s}
    C0 = 0.5 * (C[0] + C[0].T)
    out = []
    for s in grid:
        G = D * (C0 + cum[s])
        G = 0.5 * (G + G.T)
        try:
            lam = sla.eigh(G, C0, eigvals_only=True)[-1]
        except np.linalg.LinAlgError:                                                 # C(0) not positive definite (n too large for N M)
            lam = np.nan
        out.append(lam)
    return np.array(out)


def top_direction(C, D, s):
    """Generalised eigenvector of (Gamma_s, C(0)) with the largest eigenvalue."""
    B = C[1:s + 1] + np.swapaxes(C[1:s + 1], 1, 2)
    C0 = 0.5 * (C[0] + C[0].T)
    G = D * (C0 + B.sum(0))
    return sla.eigh(0.5 * (G + G.T), C0)[1][:, -1]


def scalar_tau(y, D, K, c=5.0):
    """Sokal-window IACT (iterations) of the scalar series y (M, N)."""
    C = autocov_chains(y[:, :, None], K)[:, 0, 0]
    rho = C / C[0]
    tau_s = D * (1 + 2 * np.cumsum(rho[1:]))
    ok = np.nonzero(np.arange(1, len(rho)) >= c * tau_s / D)[0]
    return float(tau_s[ok[0]] if len(ok) else tau_s[-1])


def heldout_tau(chains, D, K, c, method):
    """Direction from one half of the chains, tau of that direction on the other half, both ways (no eigenvalue-max inflation)."""
    M = chains.shape[0]
    if M < 4:
        return float("nan")
    out = []
    for tr, te in ((slice(0, M, 2), slice(1, M, 2)), (slice(1, M, 2), slice(0, M, 2))):
        C = autocov_chains(chains[tr], K, method)
        grid = sorted(set([1] + [int(round(1.5 ** j)) for j in range(1, 60) if 1.5 ** j <= C.shape[0] - 1] + [C.shape[0] - 1]))
        tau = tau_curve(C, D, grid)
        s = next((g for g, t in zip(grid, tau) if np.isfinite(t) and g >= c * t / D), grid[-1])
        v = top_direction(C, D, s)
        y = chains[te].astype(np.float64) @ v
        out.append(scalar_tau(y, D, K, c))
    return float(np.mean(out))


def iact(chains, D, K=None, c=5.0, method="auto"):
    """chains (M, N, n) saved states spaced D iterations apart -> dict(tau, s, ess, flags)."""
    M, N, n = chains.shape
    K = int(min(K if K else N // 4, N - 2))
    C = autocov_chains(chains, K, method)
    K = C.shape[0] - 1
    grid = sorted(set([1] + [int(round(1.5 ** j)) for j in range(1, 60) if 1.5 ** j <= K] + [K]))
    tau = tau_curve(C, D, grid)
    s_star, ok = K, False
    for s, t in zip(grid, tau):
        if np.isfinite(t) and s >= c * t / D:
            s_star, ok = s, True
            break
    t_star = float(tau[grid.index(s_star)])
    t_ho = heldout_tau(chains, D, K, c, method) if n > 1 else t_star
    return dict(n=n, M=M, N=N, D=D, K=K, window=int(s_star), tau_iter=t_star, tau_heldout_iter=t_ho, ess=float(M * N * D / t_star),
                window_reached=bool(ok), resolved=bool(t_star > 2 * D), long_enough=bool(N * D / t_star >= 50),
                tau_grid=dict(s=grid, tau=[float(t) for t in tau]))


def load_run(run, key=None, blocks=False):
    """(settings, summary, list of (name, array (M, N, n))) after burn-in; D = save_every."""
    summ = json.load(open(os.path.join(run, "summary.json")))
    st = summ["settings"]
    D, burn = int(st["save_every"]), int(st.get("burn", 0))
    Z = np.load(os.path.join(run, "chains.npz"))
    skip = -(-burn // D)                                                              # states at iterations 0, D, 2D, ...
    if blocks:
        names = sorted(k for k in Z.files if k.startswith("c_"))
    else:
        names = [key or ("theta" if "theta" in Z.files else "c")]
    return summ, D, skip, [(nm, np.asarray(Z[nm])[:, skip:, :]) for nm in names]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="run folder with summary.json and chains.npz")
    ap.add_argument("--blocks", action="store_true", help="DD run: one tau per block (arrays c_00, c_01, ...)")
    ap.add_argument("--key", default=None, help="array in chains.npz for a global / MSM run (default theta, else c)")
    ap.add_argument("--extra-thin", type=int, default=1, help="keep every q-th saved state (spacing q * save_every)")
    ap.add_argument("--max-lag", type=int, default=None, help="largest lag K in (thinned) samples (default N/4)")
    ap.add_argument("--c", type=float, default=5.0, help="Sokal window constant")
    ap.add_argument("--method", default="auto", choices=["auto", "fft", "direct"])
    ap.add_argument("--out", default=None, help="json output (default RUN/post/iact.json)")
    a = ap.parse_args(argv)
    summ, D0, skip, arrays = load_run(a.run, a.key, a.blocks)
    q = a.extra_thin
    res = []
    for name, x in arrays:
        x = x[:, ::q, :]
        r = iact(x, D0 * q, a.max_lag, a.c, a.method)
        r["name"] = name
        res.append(r)
        print(f"{name}: n={r['n']} N={r['N']} D={r['D']} tau={r['tau_iter']:.1f} it, held-out {r['tau_heldout_iter']:.1f} (window {r['window']}/{r['K']}) "
              f"ESS={r['ess']:.0f} reached={r['window_reached']} resolved={r['resolved']} long_enough={r['long_enough']}")
    out = dict(run=a.run, save_every=D0, extra_thin=q, burn_states=skip, c=a.c, blocks=res,
               tau_max_iter=max(r["tau_iter"] for r in res), ess_min=min(r["ess"] for r in res))
    sec, nit = summ.get("sec_per_chain"), summ["settings"].get("n_iter")
    if sec and nit:
        cpu = sec * len(res) * res[0]["M"]                                           # all block chains of the run
        out["ess_min_per_cpu_sec"] = out["ess_min"] / cpu
    path = a.out or os.path.join(a.run, "post", "iact.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(out, open(path, "w"), indent=1)
    print(f"largest tau {out['tau_max_iter']:.1f} iterations; smallest ESS {out['ess_min']:.0f}; written {path}")
    return out


if __name__ == "__main__":
    main()
