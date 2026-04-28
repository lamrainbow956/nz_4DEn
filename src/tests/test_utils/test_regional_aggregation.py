"""
Tests for regional aggregation utilities
"""
import pytest
import numpy as np
import sys
import os
import json
import xarray as xr

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from utils.regional_aggregation import (
    aggregate_flux_to_regions,
    aggregate_jacobian_columns,
    distribute_regions_to_grid_by_prior,
    get_region_centroids,
    get_regional_aggregation_config,
    get_regional_redistribution_config,
    resolve_flux_redistribution_method,
)


class TestAggregateFluxToRegions:
    """Test flux aggregation function"""

    def test_aggregate_flux_with_mean_method(self):
        """Test flux aggregation with mean method"""
        # Create test flux data (n_time=3, n_grid=6)
        flux = np.array([
            [1, 2, 3, 4, 5, 6],
            [10, 20, 30, 40, 50, 60],
            [100, 200, 300, 400, 500, 600]
        ])

        # Region map: 2 regions, each with 3 grids
        region_map = {
            0: [0, 1, 2],  # Region 0: grids 0,1,2
            1: [3, 4, 5]   # Region 1: grids 3,4,5
        }

        # Aggregate with mean
        result = aggregate_flux_to_regions(
            flux, region_map, n_regions=2,
            region_areas=None, aggregation_method='mean'
        )

        # Expected: mean of each region
        expected = np.array([
            [2, 5],
            [20, 50],
            [200, 500]
        ])

        assert result.shape == (3, 2)
        np.testing.assert_array_equal(result, expected)

    def test_aggregate_flux_with_sum_method(self):
        """Test flux aggregation with sum method"""
        flux = np.array([
            [1, 2, 3, 4, 5, 6],
            [10, 20, 30, 40, 50, 60]
        ])

        region_map = {
            0: [0, 1, 2],
            1: [3, 4, 5]
        }

        result = aggregate_flux_to_regions(
            flux, region_map, n_regions=2,
            region_areas=None, aggregation_method='sum'
        )

        # Expected: sum of each region
        expected = np.array([
            [6, 15],
            [60, 150]
        ])

        assert result.shape == (2, 2)
        np.testing.assert_array_equal(result, expected)


class TestAggregateJacobianColumns:
    """Test Jacobian aggregation function"""

    def test_aggregate_jacobian_with_mean_method(self):
        """Test Jacobian aggregation with mean method"""
        # Create test Jacobian (n_obs=2, n_time * n_grid = 3 * 4 = 12)
        H = np.ones((2, 12))
        H[0, :] = np.arange(12)
        H[1, :] = np.arange(12, 24)

        # Region map: 2 regions, each with 2 grids
        region_map = {
            0: [0, 1],
            1: [2, 3]
        }

        result = aggregate_jacobian_columns(
            H, region_map, n_regions=2, n_time_steps=3,
            aggregation_method='mean'
        )

        # Expected shape: (2, n_time * n_regions) = (2, 6)
        assert result.shape == (2, 6)

    def test_aggregate_jacobian_with_sum_method(self):
        """Test Jacobian aggregation with sum method"""
        H = np.ones((2, 12))
        H[0, :] = np.arange(12)
        H[1, :] = np.arange(12, 24)

        region_map = {
            0: [0, 1],
            1: [2, 3]
        }

        result = aggregate_jacobian_columns(
            H, region_map, n_regions=2, n_time_steps=3,
            aggregation_method='sum'
        )

        assert result.shape == (2, 6)


class TestRegionalAggregationConfig:
    """Test region map loading and custom native-region merge support."""

    def test_get_regional_aggregation_config_supports_native_region_merge_map(self):
        root = os.path.join("E:/CARBON-NZ/tests/.tmp", "regional-aggregation-config")
        if os.path.exists(root):
            import shutil
            shutil.rmtree(root, ignore_errors=True)
        grid_dir = os.path.join(root, "grid")
        os.makedirs(grid_dir, exist_ok=True)

        ds = xr.Dataset(
            data_vars={
                "regidx": (("lat", "lon"), np.array([[0, 1], [2, 2]], dtype=float)),
                "grididx": (("lat", "lon"), np.array([[0, 1], [2, 3]], dtype=float)),
                "land": (("lat", "lon"), np.ones((2, 2), dtype=float)),
                "area": (("lat", "lon"), np.array([[1.0, 2.0], [3.0, 4.0]], dtype=float)),
            },
            coords={"lat": [0.0, 1.0], "lon": [10.0, 11.0]},
        )
        ds.to_netcdf(os.path.join(grid_dir, "grid_test.nc"))

        region_map_path = os.path.join(grid_dir, "custom_merge.json")
        with open(region_map_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "n_regions": 2,
                    "index_space": "native_region",
                    "region_map": {
                        "0": [0, 1],
                        "1": [2],
                    },
                },
                f,
            )

        n_regions, region_map, region_areas = get_regional_aggregation_config(
            {
                "input_dir": root,
                "grid_file": "grid_test.nc",
                "region_map_file": region_map_path,
            }
        )

        assert n_regions == 2
        np.testing.assert_array_equal(region_map[0], np.array([0, 1]))
        np.testing.assert_array_equal(region_map[1], np.array([2]))
        assert region_areas[0] == 3.0
        assert region_areas[1] == 7.0

    def test_get_region_centroids_uses_configured_grid_file(self):
        root = os.path.join("E:/CARBON-NZ/tests/.tmp", "regional-centroids-gridfile")
        if os.path.exists(root):
            import shutil
            shutil.rmtree(root, ignore_errors=True)
        grid_dir = os.path.join(root, "grid")
        os.makedirs(grid_dir, exist_ok=True)

        ds = xr.Dataset(
            data_vars={
                "regidx": (("lat", "lon"), np.array([[0, 1], [0, 1]], dtype=float)),
                "grididx": (("lat", "lon"), np.array([[0, 1], [2, 3]], dtype=float)),
                "land": (("lat", "lon"), np.ones((2, 2), dtype=float)),
                "area": (("lat", "lon"), np.ones((2, 2), dtype=float)),
            },
            coords={"lat": [10.0, 20.0], "lon": [100.0, 130.0]},
        )
        ds.to_netcdf(os.path.join(grid_dir, "grid_test.nc"))

        centroids = get_region_centroids(
            {
                "input_dir": root,
                "grid_file": "grid_test.nc",
            },
            region_map={
                0: np.array([0, 2]),
                1: np.array([1, 3]),
            },
        )

        assert centroids == [(15.0, 100.0), (15.0, 130.0)]

    def test_get_regional_redistribution_config_expands_native_region_members_to_land_cells(self):
        root = os.path.join("E:/CARBON-NZ/tests/.tmp", "regional-redistribution-config")
        if os.path.exists(root):
            import shutil
            shutil.rmtree(root, ignore_errors=True)
        grid_dir = os.path.join(root, "grid")
        os.makedirs(grid_dir, exist_ok=True)

        ds = xr.Dataset(
            data_vars={
                "regidx": (("lat", "lon"), np.array([[0, 0, 1], [1, 2, 2]], dtype=float)),
                "grididx": (("lat", "lon"), np.array([[0, 0, 1], [1, 2, 2]], dtype=float)),
                "land": (("lat", "lon"), np.ones((2, 3), dtype=float)),
                "area": (("lat", "lon"), np.ones((2, 3), dtype=float)),
            },
            coords={"lat": [0.0, 1.0], "lon": [10.0, 11.0, 12.0]},
        )
        ds.to_netcdf(os.path.join(grid_dir, "grid_test.nc"))

        region_map_path = os.path.join(grid_dir, "custom_merge.json")
        with open(region_map_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "n_regions": 2,
                    "index_space": "native_region",
                    "region_map": {
                        "0": [0, 1],
                        "1": [2],
                    },
                },
                f,
            )

        n_regions, region_map, region_areas = get_regional_redistribution_config(
            {
                "input_dir": root,
                "grid_file": "grid_test.nc",
                "prior_flux_grid_file": "grid_test.nc",
                "region_map_file": region_map_path,
            }
        )

        assert n_regions == 2
        np.testing.assert_array_equal(region_map[0], np.array([0, 1, 2, 3]))
        np.testing.assert_array_equal(region_map[1], np.array([4, 5]))
        assert region_areas[0] == 4.0
        assert region_areas[1] == 2.0


class TestRegionalRedistribution:
    """Test stable redistribution from regions back to grid space."""

    def test_resolve_flux_redistribution_method_defaults_to_mean_for_native_region_rawobs(self):
        root = os.path.join("E:/CARBON-NZ/tests/.tmp", "regional-redistribution-method")
        if os.path.exists(root):
            import shutil
            shutil.rmtree(root, ignore_errors=True)
        grid_dir = os.path.join(root, "grid")
        os.makedirs(grid_dir, exist_ok=True)

        region_map_path = os.path.join(grid_dir, "custom_merge.json")
        with open(region_map_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "n_regions": 2,
                    "index_space": "native_region",
                    "region_map": {
                        "0": [0],
                        "1": [1],
                    },
                },
                f,
            )

        method = resolve_flux_redistribution_method(
            {
                "input_dir": root,
                "region_map_file": region_map_path,
                "use_raw_observation_operator": True,
                "flux_aggregation_method": "sum",
            }
        )

        assert method == "mean"

    def test_distribute_regions_to_grid_by_prior_uses_nonnegative_weights_for_mixed_sign_prior(self):
        regional_flux = np.array([[6.0]])
        region_map = {0: np.array([0, 1, 2])}
        prior_flux_grid = np.array([[2.0, -1.0, 1.0]])

        result = distribute_regions_to_grid_by_prior(
            regional_flux=regional_flux,
            region_map=region_map,
            n_grid=3,
            prior_flux_grid=prior_flux_grid,
            time_indices=np.array([0]),
            aggregation_method='mean',
        )

        assert np.all(result >= 0.0)
        assert np.isclose(result.mean(), 6.0)

    def test_distribute_regions_to_grid_by_prior_falls_back_when_local_template_is_zero(self):
        regional_flux = np.array([[3.0]])
        region_map = {0: np.array([0, 1, 2])}
        prior_flux_grid = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 2.0, 3.0],
        ])

        result = distribute_regions_to_grid_by_prior(
            regional_flux=regional_flux,
            region_map=region_map,
            n_grid=3,
            prior_flux_grid=prior_flux_grid,
            time_indices=np.array([0]),
            aggregation_method='mean',
        )

        assert np.isclose(result.mean(), 3.0)
        assert result[0, 2] > result[0, 1] > result[0, 0]
