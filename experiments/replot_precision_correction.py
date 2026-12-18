"""
Redraw the covariance-correction figure of msm_precision_correction.py from saved fields, without the chains.

    python experiments/replot_precision_correction.py --dir reports/msm_precision_correction/d6_64chains \
        [--ref runs/msm_local_kle_2026-11/exp1_global/post/fields.npz] [--title-size 30]

Reads DIR/fields_figure.npz if present (written by msm_precision_correction.py from now on); otherwise
DIR/fields_corrected.npz plus the global posterior sd from --ref.  Overwrites DIR/msm_precision_correction.{png,pdf}.
"""
import _common  # noqa: F401
import argparse
import json
import os

import numpy as np

from msm_precision_correction import draw_figure, TITLE_SIZE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--ref", default="runs/msm_local_kle_2026-11/exp1_global/post/fields.npz")
    ap.add_argument("--title-size", type=float, default=TITLE_SIZE)
    a = ap.parse_args()
    f = os.path.join(a.dir, "fields_figure.npz")
    if os.path.exists(f):
        z = np.load(f)
        args = [z[k] for k in ("mean_g", "sd_g", "mean_ms", "sd_ms", "mean_c", "sd_c")]
        n, modes = int(z["grid_n"]), int(z["local_modes"])
    else:
        z = np.load(os.path.join(a.dir, "fields_corrected.npz"))
        R = np.load(a.ref)
        mean_g, sd_g = R["run_logk_mean"], R["run_logk_sd"]
        assert np.allclose(mean_g, z["logk_mean_global"]), "--ref is not the reference this correction used"
        args = [mean_g, sd_g, z["logk_mean_msm"], z["logk_sd_msm"], z["logk_mean_corrected"], z["logk_sd_corrected"]]
        n = int(z["grid_n"])
        s = json.load(open(os.path.join(a.dir, "summary.json")))
        modes = s.get("args", s)["primal_dim"]
    draw_figure(*args, n, modes, os.path.join(a.dir, "msm_precision_correction"), a.title_size)
    print("wrote", os.path.join(a.dir, "msm_precision_correction.png"))


if __name__ == "__main__":
    main()
