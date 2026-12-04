"""LaTeX table of the convergence diagnostics for the paper (pCN and the three unmasked GLAM arms, 100 000 iterations, tail 40 000 -> 100 000).

    python paper_table.py [--tables DIR] [--out paper_table_convergence.tex]

Reads tables/e6_glam_<tag>/{mpsrf.json, rho_acc.json}; rho_acc.json is written by experiments/s80k_rho_acc.py on the cluster.  Without it the
acceptance and rho columns are left out.  Columns: MPSRF of rho (whitened coordinate), of the first 100 coefficients and of block 0; max and median
PSRF over all 6001 coordinates; acceptance rate of all moves over the tail; median of rho = exp(0.75 w) over the tail samples of all chains.
"""
import argparse
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ARMS = [("pCN", "s80k_pcn"), ("GLAM current", "s80k_glam1"), ("GLAM all", "s80k_glam1_best"), ("GLAM multi", "s80k_glamN")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", default=os.path.join(ROOT, "runs", "cluster", "tables"))
    ap.add_argument("--out", default="paper_table_convergence.tex")
    ap.add_argument("--end", type=int, default=100000)
    a = ap.parse_args()
    rows, extra = [], True
    for nm, tag in ARMS:
        d = os.path.join(a.tables, f"e6_glam_{tag}")
        m = json.load(open(os.path.join(d, "mpsrf.json")))
        c, p = m["curves"], m["psrf_final"]
        r = [f"{c['rho (w)']['final_mpsrf']:.3f}", f"{c['first 100']['final_mpsrf']:.2f}", f"{c['block 0']['final_mpsrf']:.2f}",
             f"{p['max']:.3f}", f"{p['median']:.3f}"]
        f = os.path.join(d, "rho_acc.json")
        if os.path.exists(f):
            w = [x for x in json.load(open(f))["windows"] if x["end"] == a.end][0]
            r += [f"{w['acceptance']['all']:.3f}", f"{w['rho']['median']:.3f}"]
        else:
            extra = False
        rows.append((nm, r))
    heads = ["MPSRF $\\rho$", "MPSRF first 100", "MPSRF block 0", "PSRF max", "PSRF median"] + (["acceptance rate", "median $\\rho$"] if extra else [])
    with open(a.out, "w") as fh:
        fh.write("\\begin{tabular}{l" + "r" * len(heads) + "}\n\\toprule\n")
        fh.write("method & " + " & ".join(heads) + " \\\\\n\\midrule\n")
        for nm, r in rows:
            fh.write(nm + " & " + " & ".join(r) + " \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")
    print(open(a.out).read())
    if not extra:
        print("% rho_acc.json missing for some arm: acceptance and median rho columns left out")


if __name__ == "__main__":
    main()
