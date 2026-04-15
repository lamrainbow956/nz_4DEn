"""Tests for chi_squared module"""

import numpy as np
import sys
sys.path.insert(0, 'src')

from fourdenvar.diagnostics.chi_squared import (
    calculate_reduced_chi_squared,
    adjust_obs_error_scale
)


def test_chi_squared_perfect_fit():
    """Test chi-squared with perfect fit"""
    y_obs = np.array([1.0, 2.0, 3.0])
    y_posterior = y_obs.copy()  # Perfect fit
    R = np.eye(3) * 0.1  # Variance

    chi2 = calculate_reduced_chi_squared(y_obs, y_posterior, R)
    assert np.isclose(chi2, 0.0, atol=1e-10), f"Expected 0.0, got {chi2}"
    print("[PASS] Perfect fit test passed")


def test_chi_squared_expected_value():
    """Test chi-squared with expected random residuals"""
    np.random.seed(42)
    y_obs = np.random.randn(100)
    # Generate residuals with variance matching R
    residual = np.random.randn(100) * np.sqrt(0.1)
    y_posterior = y_obs - residual
    R = np.eye(100) * 0.1

    chi2 = calculate_reduced_chi_squared(y_obs, y_posterior, R)
    # For random residuals, chi2 should be close to 1.0
    assert 0.5 < chi2 < 1.5, f"Expected ~1.0, got {chi2}"
    print(f"[PASS] Expected value test passed (chi2={chi2:.3f})")


def test_adjust_obs_error_scale():
    """Test observation error scale adjustment"""
    # chi2 > 1: should increase error
    new_scale = adjust_obs_error_scale(chi2=2.0, current_scale=0.1, target=1.0)
    assert new_scale > 0.1, f"Expected increase, got {new_scale}"
    assert np.isclose(new_scale, 0.1 * np.sqrt(2.0)), f"Expected {0.1*np.sqrt(2.0)}, got {new_scale}"

    # chi2 < 1: should decrease error
    new_scale = adjust_obs_error_scale(chi2=0.5, current_scale=0.1, target=1.0)
    assert new_scale < 0.1, f"Expected decrease, got {new_scale}"
    assert np.isclose(new_scale, 0.1 * np.sqrt(0.5)), f"Expected {0.1*np.sqrt(0.5)}, got {new_scale}"

    print("[PASS] Error scale adjustment test passed")


if __name__ == '__main__':
    test_chi_squared_perfect_fit()
    test_chi_squared_expected_value()
    test_adjust_obs_error_scale()
    print("\nAll chi-squared tests passed!")
