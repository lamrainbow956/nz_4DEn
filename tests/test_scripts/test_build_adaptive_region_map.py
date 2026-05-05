from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SCRIPTS_DIR))

from build_adaptive_region_map import (  # noqa: E402
    compute_region_scores,
    normalize_metric,
    resolve_effective_weights,
)


def test_normalize_metric_returns_zeros_for_constant_values():
    normalized = normalize_metric([5, 5, 5])

    np.testing.assert_allclose(normalized, np.zeros(3))


def test_resolve_effective_weights_redistributes_available_terms():
    effective_weights = resolve_effective_weights(
        {
            "sensitivity": 0.45,
            "prior_flux": 0.25,
            "prior_variability": 0.15,
            "prior_uncertainty": 0.10,
            "coverage": 0.05,
        },
        available_terms={"sensitivity", "prior_flux"},
    )

    assert effective_weights == {
        "sensitivity": 0.45 / 0.70,
        "prior_flux": 0.25 / 0.70,
    }


def test_compute_region_scores_combines_available_metrics():
    metrics = {
        "sensitivity": [1.0, 3.0, 2.0],
        "prior_flux": [10.0, 0.0, 5.0],
        "prior_variability": None,
        "prior_uncertainty": None,
        "coverage": None,
    }

    scores, effective_weights = compute_region_scores(metrics)

    assert effective_weights == {
        "sensitivity": 0.45 / 0.70,
        "prior_flux": 0.25 / 0.70,
    }
    assert scores.shape == (3,)
    np.testing.assert_allclose(scores, [0.25 / 0.70, 0.45 / 0.70, 0.5])
    assert list(np.argsort(-scores)) == [1, 2, 0]
