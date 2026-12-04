"""Write the best sample of a GLAM run in the binary format of the group's MATLAB plotting script (tracerconcentrationtest.m,
AidanBinReadCustom), so that the 3-D cylinder figure can be drawn for it:

    python experiments/export_best_for_matlab.py --exp-tag s80k_glam1_best \
        --ref-field external/data/Kref.dat --ref-y external/data/Yref_dom38x38x45_mesh38x38x45_l2x2x2_ld500_gd4699.dat

Reads  results/e6_glam_<tag>/post/best_fields.npz   (glam_postprocess.py --fields; already there for the s80k arms)
Writes <out-dir>/ (default results/e6_glam_<tag>/post/export_matlab/)
  conc_most_likely<expnom>.bin / _shape.bin       simulated concentration of the best sample, (cells, output times)
  logperm_most_likely<expnom>.bin / _shape.bin    log-permeability field of the best sample, (nx, ny, nz)
.bin = float64 values in C order of the numpy array; _shape.bin = int64 shape (the format AidanBinReadCustom reads).

Log-permeability scale: the MATLAB figure shows the zero-mean field Y (Yref_...dat), the solver works with ln K (level about -30).
Y_ref = ln K_ref + c with one constant c, found from the two reference files (and checked to be constant), and the best sample is
shifted by the same c, so that it is on the scale of the reference panel and shares its colour limits.
"""
import _common  # noqa: F401
import argparse
import os

import numpy as np

from brho import io
from brho.darcy_external import physics_from_cfg


def write_bin(folder, name, arr):
    """name.bin = float64 values (C order); name_shape.bin = int64 shape, as read by AidanBinReadCustom."""
    a = np.ascontiguousarray(arr, dtype=np.float64)
    a.tofile(os.path.join(folder, name + ".bin"))
    np.asarray(a.shape, dtype=np.int64).tofile(os.path.join(folder, name + "_shape.bin"))


def matlab_read(folder, name):
    """What AidanBinReadCustom returns (MATLAB column-major reshape to the reversed shape), for checking."""
    shape = np.fromfile(os.path.join(folder, name + "_shape.bin"), dtype=np.int64)
    A = np.fromfile(os.path.join(folder, name + ".bin"), dtype=np.float64)
    return A.reshape(tuple(shape[::-1]), order="F")


def log_level_offset(ref_k, ref_y):
    """c with Y = ln K + c; raises if the two reference fields are not related by a constant."""
    d = np.asarray(ref_y, float).ravel() - np.log(np.asarray(ref_k, float).ravel())
    if d.std() > 1e-6 * max(1.0, abs(d.mean())):
        raise SystemExit(f"Y_ref - ln K_ref is not constant (std {d.std():.3g}): the reference files do not match")
    return float(d.mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp-tag", required=True)
    ap.add_argument("--cfg", default=os.environ.get("EXT_CFG", "external/DATA.cfg"))
    ap.add_argument("--ref-field", default=os.environ.get("EXT_REF_FIELD", "external/data/Kref.dat"), help="reference K (log is taken)")
    ap.add_argument("--ref-y", required=True, help="zero-mean reference field Yref_...dat used by the MATLAB figure")
    ap.add_argument("--expnom", default=None, help="suffix of the file names (default _<exp-tag>)")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--root", default=None, help="folder with results/ (default runs/cluster of the repo, as in the other post-processing scripts)")
    args = ap.parse_args()
    if args.root:
        os.environ["BRHO_ROOT"] = args.root
    elif "BRHO_ROOT" not in os.environ and os.path.isdir(os.path.join(io.REPO, "runs", "cluster", "results")):
        os.environ["BRHO_ROOT"] = os.path.join(io.REPO, "runs", "cluster")
    exp = io.EXP_GLAM + f"_{args.exp_tag}"
    pdir = os.path.join(io.results_dir(exp), "post")
    odir = args.out_dir or os.path.join(pdir, "export_matlab")
    os.makedirs(odir, exist_ok=True)
    ph = physics_from_cfg(args.cfg)
    grid = (ph["nx"], ph["ny"], ph["nz"])
    best = np.load(os.path.join(pdir, "best_fields.npz"))
    c = log_level_offset(np.loadtxt(args.ref_field), np.loadtxt(args.ref_y))
    lk = np.asarray(best["logperm"], float)
    conc = np.asarray(best["conc"], float)
    if lk.size != int(np.prod(grid)) or conc.shape[0] != lk.size:
        raise SystemExit(f"best_fields.npz holds {lk.size} log-permeability cells and conc {conc.shape}, expected {int(np.prod(grid))} cells")
    Y = (lk + c).reshape(grid, order="F")                       # solver cell vector (x fastest) -> (nx, ny, nz)
    nom = args.expnom if args.expnom is not None else f"_{args.exp_tag}"
    write_bin(odir, "conc_most_likely" + nom, conc)
    write_bin(odir, "logperm_most_likely" + nom, Y)
    print(f"[export] best sample of {exp} (Phi {float(best['phi']):.1f}, chain {int(best['rank'])}, iteration {int(best['iteration'])}): "
          f"conc {conc.shape}, log-permeability {Y.shape} (shifted by {c:.4f} to the scale of Y_ref) -> {odir}, expnom '{nom}'")


if __name__ == "__main__":
    main()
