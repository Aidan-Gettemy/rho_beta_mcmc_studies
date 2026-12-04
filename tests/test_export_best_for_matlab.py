import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
import export_best_for_matlab as e  # noqa: E402


def _matlab_conc(A, ncell):                                  # readConc
    return A if A.shape[0] == ncell else A.T


def _matlab_xyz(A, sz):                                      # toXYZ
    return A if A.shape == sz else np.transpose(A, (2, 1, 0))


def test_files_read_back_as_the_matlab_script_expects(tmp_path):
    sz = (4, 3, 5)
    n = int(np.prod(sz))
    rng = np.random.default_rng(0)
    conc = rng.random((n, 10))                               # solver order: cell index with x fastest, then time
    Y = rng.normal(size=sz)                                  # Y[i, j, k]
    e.write_bin(str(tmp_path), "c", conc)
    e.write_bin(str(tmp_path), "y", Y)
    C = _matlab_conc(e.matlab_read(str(tmp_path), "c"), n)
    assert C.shape == (n, 10) and np.array_equal(C, conc)
    assert np.array_equal(_matlab_xyz(e.matlab_read(str(tmp_path), "y"), sz), Y)
    # a cell vector in the solver's order, reshaped like the exporter does, lands at the right (i, j, k)
    v = np.arange(n, dtype=float)
    g = v.reshape(sz, order="F")
    assert g[1, 2, 3] == 1 + sz[0] * (2 + sz[1] * 3)


def test_offset_between_reference_fields(tmp_path):
    k = np.exp(np.random.default_rng(1).normal(size=50) - 30)
    assert e.log_level_offset(k, np.log(k) + 29.9468) == pytest.approx(29.9468)
    with pytest.raises(SystemExit):
        e.log_level_offset(k, np.log(k) + np.arange(50))
