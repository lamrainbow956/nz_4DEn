from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SCRIPTS_DIR))

from diagnose_redesigned_osse_b_structure import (
    compare_spatial_correlation_matrices,
    compute_b_direction_metrics,
    effective_rank,
    linear_analysis_increment,
)


def test_compare_spatial_correlation_matrices_reports_mismatch():
    pseudo_coords = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    physical_coords = np.array([[0.0, 0.0], [0.0, 0.1], [0.0, 0.2]])

    metrics = compare_spatial_correlation_matrices(pseudo_coords, physical_coords, corr_len_km=500.0)

    assert metrics["n_regions"] == 3
    assert metrics["offdiag_rmse"] > 0.1
    assert metrics["pseudo_offdiag_mean"] < metrics["physical_offdiag_mean"]


def test_linear_analysis_increment_matches_gaussian_update():
    h = np.array([[1.0, 0.0]])
    b = np.diag([4.0, 1.0])
    r = np.array([[1.0]])
    innovation = np.array([10.0])

    increment = linear_analysis_increment(h, innovation, r, b)

    np.testing.assert_allclose(increment, np.array([8.0, 0.0]))


def test_compute_b_direction_metrics_identifies_opposite_truth_direction():
    truth = np.array([1.0, 0.0])
    posterior = np.array([-2.0, 0.0])
    b_update = np.array([-1.0, 0.0])

    metrics = compute_b_direction_metrics(truth, posterior, b_update)

    assert metrics["posterior_vs_truth_cosine"] == -1.0
    assert metrics["b_update_vs_truth_cosine"] == -1.0
    assert metrics["posterior_vs_b_update_cosine"] == 1.0


def test_effective_rank_is_one_for_rank_one_spectrum():
    assert effective_rank(np.array([3.0, 0.0, 0.0])) == 1.0
