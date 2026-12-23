"""
Step sizes across the paper's experiments: achieved step size and acceptance, the step size that the experiment-three
fit predicts for that acceptance, and the expected jump size per iteration.

  beta_expected = beta_0 * (-Phi^{-1}(AR / 2))^(1 / gamma)       (inverse of AR(beta) = 2 Phi(-(beta/beta_0)^gamma))
                  with beta_0 of the experiment-three method of the same partition and update
                  (Table tab:fit-per-method), gamma = 0.833 (all at once) or 0.750 (one subdomain at a time).
                  Updates with no experiment-three counterpart (global blocks, one coefficient at a time): n/a.
  jump (prior units) = k beta^2 AR per iteration, k the number of coefficients moved per proposal
                  (for A.12, averaged over the blocks with their own step sizes and acceptance rates)
  jump (posterior units) = A.12 only, from the chains: mean_g AR_g beta_g^2 sum_{j in g} 1/var_j

Experiments one to three are taken from the paper's tables (sources in ROWS); A.12 from runs/a12_2026-12/*/post.json.
Writes reports/a12_steps/step_table.csv and step_table.tex.
"""
import csv
import json
import os

import numpy as np
from scipy.stats import norm

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GAMMA = {"all": 0.833, "gibbs": 0.750}
BETA0 = {("global", "all"): 0.0366, ("2x2", "all"): 0.0393, ("4x4", "all"): 0.0446, ("8x8", "all"): 0.0621,
         ("2x2", "gibbs"): 0.0868, ("4x4", "gibbs"): 0.2476, ("8x8", "gibbs"): 0.8296}

# experiment, method, update label, (partition, update) for the fit or None, k, beta, AR, source
ROWS = [
    ("1", "Global pCN", "all at once", ("global", "all"), 64, 0.0342, 0.255, "tab:ex2-body"),
    ("1", "Global pCN", "blocks of 16", None, 16, 0.0680, 0.502, "tab:ex2-body"),
    ("1", "Global pCN", "blocks of 4", None, 4, 0.1615, 0.510, "tab:ex2-body"),
    ("1", "Global pCN", "one coefficient", None, 1, 0.4981, 0.513, "tab:ex2-body"),
    ("1", "MSM 2x2", "all at once", ("2x2", "all"), 64, 0.0353, 0.257, "tab:ex2-body"),
    ("1", "MSM 2x2", "one subdomain", ("2x2", "gibbs"), 16, 0.0427, 0.504, "tab:ex2-body"),
    ("1", "MSM 2x2", "one coefficient", None, 1, 0.5038, 0.507, "tab:ex2-body"),
    ("1", "MSM 4x4", "all at once", ("4x4", "all"), 64, 0.0402, 0.255, "tab:ex2-body"),
    ("1", "MSM 4x4", "one subdomain", ("4x4", "gibbs"), 4, 0.1223, 0.503, "tab:ex2-body"),
    ("1", "MSM 4x4", "one coefficient", None, 1, 0.4906, 0.505, "tab:ex2-body"),
    ("2, r=32", "Global pCN", "all at once", ("global", "all"), 32, 0.063, 0.23, "tab:ex2-msm-settings, tab:ex2-results"),
    ("2, r=32", "MSM 2x2", "one subdomain", ("2x2", "gibbs"), 8, 0.17, 0.21, "tab:ex2-msm-settings, tab:ex2-results"),
    ("2, r=32", "MSM 4x4", "one subdomain", ("4x4", "gibbs"), 2, 0.22, 0.55, "tab:ex2-msm-settings, tab:ex2-results"),
    ("2, r=64", "Global pCN", "all at once", ("global", "all"), 64, 0.050, 0.23, "tab:ex2-msm-settings, tab:ex2-results"),
    ("2, r=64", "MSM 2x2", "one subdomain", ("2x2", "gibbs"), 16, 0.14, 0.18, "tab:ex2-msm-settings, tab:ex2-results"),
    ("2, r=64", "MSM 4x4", "one subdomain", ("4x4", "gibbs"), 4, 0.35, 0.24, "tab:ex2-msm-settings, tab:ex2-results"),
    ("2, r=64", "MSM 8x8", "one subdomain", ("8x8", "gibbs"), 1, 0.56, 0.49, "tab:ex2-msm-settings, tab:ex2-results"),
    ("2, r=128", "Global pCN", "all at once", ("global", "all"), 128, 0.053, 0.23, "tab:ex2-msm-settings, tab:ex2-results"),
    ("2, r=128", "MSM 2x2", "one subdomain", ("2x2", "gibbs"), 32, 0.19, 0.10, "tab:ex2-msm-settings, tab:ex2-results"),
    ("2, r=128", "MSM 4x4", "one subdomain", ("4x4", "gibbs"), 8, 0.39, 0.19, "tab:ex2-msm-settings, tab:ex2-results"),
    ("2, r=128", "MSM 8x8", "one subdomain", ("8x8", "gibbs"), 2, 0.80, 0.33, "tab:ex2-msm-settings, tab:ex2-results"),
    ("3", "Global pCN", "all at once", ("global", "all"), 64, 0.050, 0.19, "tab:msm-comparison"),
    ("3", "MSM 2x2", "all at once", ("2x2", "all"), 64, 0.055, 0.19, "tab:msm-comparison"),
    ("3", "MSM 2x2", "one subdomain", ("2x2", "gibbs"), 16, 0.090, 0.30, "tab:msm-comparison"),
    ("3", "MSM 4x4", "all at once", ("4x4", "all"), 64, 0.056, 0.23, "tab:msm-comparison"),
    ("3", "MSM 4x4", "one subdomain", ("4x4", "gibbs"), 4, 0.200, 0.39, "tab:msm-comparison"),
    ("3", "MSM 8x8", "all at once", ("8x8", "all"), 64, 0.084, 0.20, "tab:msm-comparison"),
    ("3", "MSM 8x8", "one subdomain", ("8x8", "gibbs"), 1, 0.635, 0.41, "tab:msm-comparison"),
]
A12 = [("G-all", "Global pCN", "all at once", ("global", "all")), ("G-one", "Global pCN", "one coef., shared step", None),
       ("G-one64", "Global pCN", "one coef., step per coef.", None)]
for F, lab in (("U", "MSM 4x4 unprojected"), ("P", "MSM 4x4 projected"), ("A", "MSM 4x4 averaged")):
    A12 += [(f"{F}-all", lab, "all at once", ("4x4", "all")),
            (f"{F}-one", lab, "one coef., shared step", None), (f"{F}-one64", lab, "one coef., step per coef.", None),
            (f"{F}-sub1", lab, "one subdomain, shared step, 50%", ("4x4", "gibbs")),
            (f"{F}-sub16", lab, "one subdomain, step per subd., 50%", ("4x4", "gibbs")),
            (f"{F}-sub1-t39", lab, "one subdomain, shared step, 39%", ("4x4", "gibbs")),
            (f"{F}-sub16-t39", lab, "one subdomain, step per subd., 39%", ("4x4", "gibbs"))]


def beta_expected(key, ar):
    if key is None or not (0 < ar < 1):
        return None
    return BETA0[key] * (-norm.ppf(ar / 2)) ** (1 / GAMMA[key[1]])


def main():
    out = os.path.join(REPO, "reports", "a12_steps")
    os.makedirs(out, exist_ok=True)
    rows = []
    for exp, meth, upd, key, k, b, ar, src in ROWS:
        rows.append(dict(exp=exp, method=meth, update=upd, k=k, beta=b, ar=ar, beta_exp=beta_expected(key, ar),
                         jump_prior=k * b * b * ar, jump_post=None, source=src))
    root = os.path.join(REPO, "runs", "a12_2026-12")
    for arm, meth, upd, key in A12:
        d = os.path.join(root, "grid", "grid-n32") if arm == "G-all" else os.path.join(root, "compare", arm)
        if not os.path.exists(os.path.join(d, "post.json")):
            continue
        p = json.load(open(os.path.join(d, "post.json")))
        beta = np.asarray(p["frozen_s"]); ar = p.get("acceptance_window", p["acceptance"])
        k = 64 if upd.startswith("all") else (1 if "coef" in upd else 4)
        jp = p.get("jump_prior")
        if jp is None:                               # round 1 post.json: approximate from the step and acceptance
            accg = p.get("acceptance_groups") or [ar]
            bb = beta if len(beta) > 1 else np.full(len(accg), beta[0])
            jp = float(np.mean(np.asarray(accg) * bb[:len(accg)] ** 2 * k))
        rows.append(dict(exp="A.12", method=meth, update=upd, k=k,
                         beta=float(beta[0]) if len(beta) == 1 else f"{beta.min():.3f}-{beta.max():.3f}",
                         ar=ar, beta_exp=beta_expected(key, ar) if len(beta) == 1 else None,
                         jump_prior=jp, jump_post=p.get("jump_posterior"), source=arm))
    cols = ["exp", "method", "update", "k", "beta", "ar", "beta_exp", "jump_prior", "jump_post", "source"]
    with open(os.path.join(out, "step_table.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, cols); w.writeheader(); w.writerows(rows)
    f = lambda x, fmt: "--" if x is None else (x if isinstance(x, str) else fmt.format(x))
    lines = [r"\begin{tabular}{lllrcccccc}", r"\toprule",
             r"Exp. & method & update & $k$ & $\beta$ & AR & $\beta_{\text{exp}}$ & $\beta/\beta_{\text{exp}}$ & jump (prior) & jump (post.) \\",
             r"\midrule"]
    for r in rows:
        ratio = (r["beta"] / r["beta_exp"]) if (r["beta_exp"] and not isinstance(r["beta"], str)) else None
        lines.append(" & ".join([r["exp"], r["method"].replace("x", r"$\times$"), r["update"].replace("%", r"\%"),
                                 str(r["k"]), f(r["beta"], "{:.4f}"), f(r["ar"], "{:.2f}"), f(r["beta_exp"], "{:.4f}"),
                                 f(ratio, "{:.2f}"), f(r["jump_prior"], "{:.4f}"), f(r["jump_post"], "{:.3f}")]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(out, "step_table.tex"), "w").write("\n".join(lines) + "\n")
    print(f"{len(rows)} rows -> {out}")
    for r in rows:
        ratio = (r["beta"] / r["beta_exp"]) if (r["beta_exp"] and not isinstance(r["beta"], str)) else None
        print(f"{r['exp']:9} {r['method']:22} {r['update']:36} k={r['k']:<4} beta={f(r['beta'],'{:.4f}'):>12} "
              f"AR={f(r['ar'],'{:.2f}')} exp={f(r['beta_exp'],'{:.4f}'):>7} ratio={f(ratio,'{:.2f}'):>5} "
              f"jp={f(r['jump_prior'],'{:.4f}')} jq={f(r['jump_post'],'{:.3f}')}")


if __name__ == "__main__":
    main()
