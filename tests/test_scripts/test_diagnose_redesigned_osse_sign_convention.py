import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SCRIPTS_DIR))

from diagnose_redesigned_osse_sign_convention import (
    compute_sign_convention_metrics,
    summarize_sign_convention_cycles,
)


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


def test_summarize_sign_convention_cycles_counts_joint_alignment():
    cycles = [
        {
            "truth_vs_innovation_cosine": 0.9,
            "posterior_vs_innovation_cosine": 0.8,
            "h_delta_truth_rmse_vs_innovation": 1.0,
            "h_delta_neg_truth_rmse_vs_innovation": 4.0,
        },
        {
            "truth_vs_innovation_cosine": 0.7,
            "posterior_vs_innovation_cosine": -0.2,
            "h_delta_truth_rmse_vs_innovation": 2.0,
            "h_delta_neg_truth_rmse_vs_innovation": 1.0,
        },
    ]

    summary = summarize_sign_convention_cycles(cycles)

    assert summary["n_cycles"] == 2
    assert summary["n_truth_and_posterior_both_align_innovation"] == 1
    assert summary["n_truth_matches_innovation_better_than_negative_truth"] == 1
    assert summary["mean_truth_vs_innovation_cosine"] == 0.8
    assert summary["mean_posterior_vs_innovation_cosine"] == 0.30000000000000004
