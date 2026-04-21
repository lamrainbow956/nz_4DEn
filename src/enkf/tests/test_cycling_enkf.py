"""
Unit tests for cycling_enkf module.
"""
import numpy as np
import pytest
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from enkf.cycling_enkf import compute_cycle_hours, compute_n_cycles


class TestComputeCycleHours:
    """Test compute_cycle_hours function."""

    def test_cycle_1_normal_window(self):
        """Cycle 1 should return hours 1-24."""
        config = {'window_length': 24, 'cycle_interval': 6}
        result = compute_cycle_hours(1, config, n_time_steps=248)
        expected = list(range(1, 25))
        assert result == expected

    def test_cycle_2_normal_window(self):
        """Cycle 2 should return hours 7-30 (advance by 6 hours from cycle 1)."""
        config = {'window_length': 24, 'cycle_interval': 6}
        result = compute_cycle_hours(2, config, n_time_steps=248)
        # start = (2-1)*6+1 = 7, end = 7+24-1 = 30
        expected = list(range(7, 31))
        assert result == expected

    def test_last_cycle_truncated(self):
        """Last cycle should be truncated at month boundary."""
        config = {'window_length': 24, 'cycle_interval': 6}
        # For 248-hour month: n_cycles = 39
        # Cycle 39: start = (39-1)*6+1 = 229, end = 229+24-1 = 252
        # But n_time_steps = 248, so end = 248
        result = compute_cycle_hours(39, config, n_time_steps=248)
        expected = list(range(229, 249))  # 229-248 (20 hours)
        assert result == expected

    def test_custom_window_length(self):
        """Test with custom window length."""
        config = {'window_length': 12, 'cycle_interval': 6}
        result = compute_cycle_hours(3, config, n_time_steps=248)
        expected = list(range(13, 25))  # start=(3-1)*6+1=13, end=13+12-1=24
        assert result == expected


class TestComputeNCycles:
    """Test compute_n_cycles function."""

    def test_n_cycles_248_hours(self):
        """For 248-hour month, should return 39 cycles."""
        config = {'window_length': 24, 'cycle_interval': 6}
        result = compute_n_cycles(config, n_time_steps=248)
        # Formula: ceil((248-24)/6) + 1 = ceil(37.33) + 1 = 38 + 1 = 39
        assert result == 39

    def test_n_cycles_720_hours(self):
        """For 720-hour month (30 days), should return ~117 cycles."""
        config = {'window_length': 24, 'cycle_interval': 6}
        result = compute_n_cycles(config, n_time_steps=720)
        assert result == 117
