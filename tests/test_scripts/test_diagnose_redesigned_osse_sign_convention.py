import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SCRIPTS_DIR))

from diagnose_redesigned_osse_sign_convention import compute_sign_convention_metrics


def test_compute_sign_convention_metrics_reports_alignment():
    innovation = np.array([1.0, -2.0, 3.0])
    h_delta_truth = np.array([2.0, -4.0, 6.0])
    h_delta_posterior = np.array([-1.0, 2.0, -3.0])

    metrics = compute_sign_convention_metrics(innovation, h_delta_truth, h_delta_posterior)

    assert metrics["truth_vs_innovation_correlation"] == 1.0
    assert metrics["truth_vs_innovation_cosine"] == 1.0
    assert metrics["truth_vs_innovation_sign_match_fraction"] == 1.0
    assert metrics["posterior_vs_innovation_correlation"] == -1.0
    assert metrics["posterior_vs_innovation_cosine"] == -1.0
    assert metrics["posterior_vs_innovation_sign_match_fraction"] == 0.0


def test_compute_sign_convention_metrics_ignores_zero_sign_pairs():
    metrics = compute_sign_convention_metrics(
        np.array([1.0, 0.0, -1.0]),
        np.array([2.0, 5.0, 0.0]),
        np.array([1.0, -1.0, -1.0]),
    )

    assert metrics["truth_vs_innovation_sign_match_fraction"] == 1.0
    assert metrics["truth_vs_innovation_n_sign_pairs"] == 1
    assert metrics["posterior_vs_innovation_sign_match_fraction"] == 1.0
    assert metrics["posterior_vs_innovation_n_sign_pairs"] == 2
