"""Pull the posterior mean and standard deviation of ln K of several arms into ONE small file for the appendix figures (run where the results are).

    python experiments/export_logperm_slices.py            # pCN, GLAM one anchor + memory (2b), GLAM many anchors (3)

Reads results/e6_glam_<tag>/post/field_stats.npz (glam_postprocess.py --fields: logperm_mean, logperm_std, solver cell order, x fastest) and writes
tables/logperm_slices/slices.npz with float32 arrays mean_<name>, std_<name> of shape (nx, ny, nz), indexed [i, j, k] (x = i, y = j, z = k), in ln K
units (level about -30; the figure script shifts it to the scale of the reference field).  About 1.5 MB for three arms.
"""
import _common  # noqa: F401
import argparse
import os

import numpy as np

from brho import io
from brho.darcy_external import physics_from_cfg

ARMS = [("pcn", "s80k_pcn"), ("glam1_best", "s80k_glam1_best"), ("glamN", "s80k_glamN")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cfg", default=os.environ.get("EXT_CFG", "external/DATA.cfg"))
    ap.add_argument("--root", default=None)
    args = ap.parse_args()
    if args.root:
        os.environ["BRHO_ROOT"] = args.root
    elif "BRHO_ROOT" not in os.environ and os.path.isdir(os.path.join(io.REPO, "runs", "cluster", "results")):
        os.environ["BRHO_ROOT"] = os.path.join(io.REPO, "runs", "cluster")
    ph = physics_from_cfg(args.cfg)
    grid = (ph["nx"], ph["ny"], ph["nz"])
    out = {}
    for name, tag in ARMS:
        z = np.load(os.path.join(io.results_dir(io.EXP_GLAM + f"_{tag}"), "post", "field_stats.npz"))
        for key, src in (("mean", "logperm_mean"), ("std", "logperm_std")):
            v = np.asarray(z[src], float)
            if v.size != int(np.prod(grid)):
                raise SystemExit(f"{tag}: {src} has {v.size} cells, expected {int(np.prod(grid))}")
            out[f"{key}_{name}"] = v.reshape(grid, order="F").astype(np.float32)
    d = os.path.join(io.tables_dir(io.EXP_GLAM + "_s80k_pcn"), "..", "logperm_slices")
    d = os.path.normpath(d)
    os.makedirs(d, exist_ok=True)
    np.savez_compressed(os.path.join(d, "slices.npz"), grid=np.array(grid), **out)
    print("written", os.path.join(d, "slices.npz"), {k: v.shape for k, v in out.items()})


if __name__ == "__main__":
    main()
