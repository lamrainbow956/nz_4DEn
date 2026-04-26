import numpy as np

from scripts.compare_dilution_compression import compare_hx_arrays, summarize_difference


def test_summarize_difference_reports_basic_statistics():
    left = np.array([1.0, 3.0, 5.0])
    right = np.array([1.0, 1.0, 1.0])

    summary = summarize_difference(left, right)

    assert summary["n_values"] == 3
    assert summary["max_abs_diff"] == 4.0
    assert np.isclose(summary["mean_abs_diff"], 2.0)
    assert np.isclose(summary["rmse"], np.sqrt((0.0**2 + 2.0**2 + 4.0**2) / 3.0))


def test_compare_hx_arrays_reports_bias_and_correlation():
    hx_raw = np.array([1.0, 2.0, 3.0, 4.0])
    hx_cmp = np.array([1.5, 1.5, 3.5, 3.5])

    summary = compare_hx_arrays(hx_raw, hx_cmp)

    assert "bias" in summary
    assert "correlation" in summary
    assert np.isclose(summary["bias"], np.mean(hx_raw - hx_cmp))


def test_summarize_difference_rejects_shape_mismatch():
    left = np.array([[1.0], [2.0]])
    right = np.array([1.0, 2.0])

    try:
        summarize_difference(left, right)
    except ValueError as exc:
        assert "matching shapes" in str(exc)
    else:
        raise AssertionError("Expected summarize_difference to reject shape mismatch")


def test_compare_hx_arrays_handles_constant_inputs_without_nan_correlation():
    hx_raw = np.array([1.0, 1.0, 1.0, 1.0])
    hx_cmp = np.array([1.0, 1.0, 1.0, 1.0])

    summary = compare_hx_arrays(hx_raw, hx_cmp)

    assert np.isfinite(summary["correlation"])
    assert summary["correlation"] == 1.0
