from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import json
import os
import shutil
import sys
import uuid

import numpy as np
import pytest
import xarray as xr
import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_center60_prior_coverage.py"
REAL_GRID_PATH = REPO_ROOT / "input_dir" / "grid" / "grid3_new_regions_smooth.nc"


def _load_module():
    spec = spec_from_file_location("run_center60_prior_coverage", SCRIPT_PATH)
    module = module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_compute_prior_valid_bounds_returns_expected_extent():
    module = _load_module()
    prior = xr.Dataset(
        {
            "NEE": (
                ["time", "lat", "lon"],
                np.array(
                    [
                        [[np.nan, 1.0], [2.0, np.nan]],
                        [[np.nan, 3.0], [4.0, np.nan]],
                    ]
                ),
            )
        },
        coords={"time": [0, 1], "lat": [10.0, 20.0], "lon": [100.0, 200.0]},
    )

    bounds = module.compute_prior_valid_bounds(prior["NEE"])

    assert bounds == {
        "lat_min": 10.0,
        "lat_max": 20.0,
        "lon_min": 100.0,
        "lon_max": 200.0,
    }


def test_compute_prior_valid_bounds_supports_nonstandard_spatial_dim_order():
    module = _load_module()
    prior = xr.DataArray(
        np.array(
            [
                [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
                [[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]],
            ]
        ),
        dims=("lon", "time", "lat"),
        coords={"time": [0, 1, 2], "lat": [10.0, 20.0], "lon": [100.0, 200.0]},
    )

    bounds = module.compute_prior_valid_bounds(prior)

    assert bounds == {
        "lat_min": 10.0,
        "lat_max": 20.0,
        "lon_min": 100.0,
        "lon_max": 200.0,
    }


def test_compute_prior_valid_bounds_raises_for_no_finite_spatial_support():
    module = _load_module()
    prior = xr.DataArray(
        np.full((2, 2, 2), np.nan),
        dims=("time", "lat", "lon"),
        coords={"time": [0, 1], "lat": [10.0, 20.0], "lon": [100.0, 200.0]},
    )

    with pytest.raises(ValueError, match="no finite spatial support"):
        module.compute_prior_valid_bounds(prior)


def test_crop_grid_to_prior_bounds_keeps_only_land_cells_inside_prior_extent():
    module = _load_module()
    grid = xr.Dataset(
        {
            "land": (["lat", "lon"], np.array([[1, 1], [1, 0]], dtype=np.int64)),
            "grididx": (["lat", "lon"], np.array([[0, 1], [2, 3]], dtype=np.int64)),
            "regidx": (["lat", "lon"], np.array([[0, 1], [1, 2]], dtype=np.int64)),
            "area": (["lat", "lon"], np.ones((2, 2), dtype=float)),
        },
        coords={"lat": [10.0, 20.0], "lon": [100.0, 200.0]},
    )

    cropped = module.crop_grid_to_prior_bounds(
        grid,
        {"lat_min": 9.0, "lat_max": 21.0, "lon_min": 90.0, "lon_max": 210.0},
    )

    assert int((cropped["land"].values == 1).sum()) == 3
    assert cropped["grididx"].dtype.kind == "f"
    assert cropped["regidx"].dtype.kind == "f"
    assert np.isnan(cropped["grididx"].values[1, 1])
    assert np.isnan(cropped["regidx"].values[1, 1])


def test_real_grid_index_variables_are_integer_typed():
    with xr.open_dataset(REAL_GRID_PATH) as ds:
        assert ds["grididx"].dtype == np.int64
        assert ds["regidx"].dtype == np.int64


def test_build_cropped_native_region_map_keeps_only_regions_present_in_cropped_grid():
    module = _load_module()
    cropped_grid = xr.Dataset(
        {
            "land": (["lat", "lon"], np.array([[1, 1], [1, 0]], dtype=float)),
            "regidx": (["lat", "lon"], np.array([[0, 1], [1, np.nan]], dtype=float)),
        },
        coords={"lat": [10.0, 20.0], "lon": [100.0, 200.0]},
    )

    region_map = module.build_cropped_native_region_map(
        cropped_grid, "grid3_prior_coverage.nc"
    )

    assert region_map["n_regions"] == 2
    assert region_map["index_space"] == "native_region"
    assert region_map["source_grid_file"] == "grid3_prior_coverage.nc"
    assert region_map["native_regions"] == [0, 1]
    assert region_map["region_map"] == {"0": [0], "1": [1]}


def test_build_cropped_native_region_map_returns_empty_payload_when_no_land_regions_present():
    module = _load_module()
    cropped_grid = xr.Dataset(
        {
            "land": (["lat", "lon"], np.array([[0, 0], [0, 0]], dtype=float)),
            "regidx": (["lat", "lon"], np.array([[0, 1], [1, np.nan]], dtype=float)),
        },
        coords={"lat": [10.0, 20.0], "lon": [100.0, 200.0]},
    )

    region_map = module.build_cropped_native_region_map(
        cropped_grid, "grid3_prior_coverage.nc"
    )

    assert region_map == {
        "n_regions": 0,
        "index_space": "native_region",
        "source_grid_file": "grid3_prior_coverage.nc",
        "native_regions": [],
        "region_map": {},
    }


def test_build_priorcov_config_updates_only_target_grid_artifacts():
    module = _load_module()
    base = {
        "name": "cara_fourdenvar_grid3_small_osse_2023_08_tunedb_corr_s500_b4_center60",
        "grid_file": "grid3_new_regions_smooth.nc",
        "prior_flux_grid_file": "grid3_new_regions_smooth.nc",
        "region_map_file": "input_dir/grid/region_map_grid3_center60_native47.json",
        "n_regions": 47,
        "B_scale_static": 1.2e-07,
    }

    derived = module.build_priorcov_config(
        base,
        "grid3_prior_coverage.nc",
        "input_dir/grid/region_map_grid3_prior_coverage_native12.json",
        12,
    )

    assert derived["name"].endswith("_priorcov")
    assert derived["grid_file"] == "grid3_prior_coverage.nc"
    assert derived["prior_flux_grid_file"] == "grid3_prior_coverage.nc"
    assert derived["region_map_file"].endswith(
        "region_map_grid3_prior_coverage_native12.json"
    )
    assert derived["n_regions"] == 12
    assert derived["B_scale_static"] == base["B_scale_static"]


def test_build_run_command_points_to_derived_config():
    module = _load_module()

    command = module.build_run_command(
        "config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov.yml"
    )

    assert command == [
        sys.executable,
        "src/run_inversion.py",
        "-c",
        "config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov.yml",
    ]


def test_prepare_and_run_prior_coverage_writes_outputs_and_invokes_run_command(monkeypatch):
    module = _load_module()
    workspace = _make_test_workspace("priorcov-orchestration")
    try:
        config_dir = workspace / "config"
        grid_dir = workspace / "input_dir" / "grid"
        prior_dir = workspace / "input_dir" / "priors"
        config_dir.mkdir(parents=True)
        grid_dir.mkdir(parents=True)
        prior_dir.mkdir(parents=True)

        prior_path = prior_dir / "prior_perturb.nc"
        grid_path = grid_dir / "grid3_new_regions_smooth.nc"
        base_config_path = (
            config_dir
            / "config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_center60.yml"
        )

        xr.Dataset(
            {
                "NEE": (
                    ["time", "lat", "lon"],
                    np.array([[[np.nan, 1.0], [2.0, np.nan]]], dtype=float),
                )
            },
            coords={"time": [0], "lat": [10.0, 20.0], "lon": [100.0, 200.0]},
        ).to_netcdf(prior_path)

        xr.Dataset(
            {
                "land": (["lat", "lon"], np.array([[0, 1], [1, 0]], dtype=np.int64)),
                "grididx": (
                    ["lat", "lon"],
                    np.array([[0, 1], [2, 3]], dtype=np.int64),
                ),
                "regidx": (
                    ["lat", "lon"],
                    np.array([[0, 10], [11, 12]], dtype=np.int64),
                ),
            },
            coords={"lat": [10.0, 20.0], "lon": [100.0, 200.0]},
        ).to_netcdf(grid_path)

        base_config = {
            "name": "cara_fourdenvar_grid3_small_osse_2023_08_tunedb_corr_s500_b4_center60",
            "input_dir": str(workspace / "input_dir"),
            "prior_flux": str(prior_path),
            "grid_file": "grid3_new_regions_smooth.nc",
            "prior_flux_grid_file": "grid3_new_regions_smooth.nc",
            "region_map_file": "input_dir/grid/region_map_grid3_center60_native47.json",
            "n_regions": 47,
            "B_scale_static": 1.2e-07,
        }
        base_config_path.write_text(
            yaml.safe_dump(base_config, sort_keys=False), encoding="utf-8"
        )

        calls: list[tuple[list[str], bool, Path]] = []

        def fake_run(command, check, cwd):
            calls.append((command, check, Path(cwd)))

        monkeypatch.setattr(module.subprocess, "run", fake_run)

        result = module.prepare_and_run_prior_coverage(base_config_path)

        derived_config_path = (
            config_dir
            / "config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov.yml"
        )
        derived_grid_path = grid_dir / "grid3_prior_coverage.nc"
        region_map_path = grid_dir / "region_map_grid3_prior_coverage_native2.json"

        assert result == {
            "grid_path": derived_grid_path,
            "region_map_path": region_map_path,
            "config_path": derived_config_path,
            "command": [
                sys.executable,
                "src/run_inversion.py",
                "-c",
                str(derived_config_path.relative_to(workspace)).replace("\\", "/"),
            ],
        }
        assert calls == [(result["command"], True, workspace)]

        with xr.open_dataset(derived_grid_path) as derived_grid:
            assert list(derived_grid["lat"].values) == [10.0, 20.0]
            assert list(derived_grid["lon"].values) == [100.0, 200.0]
            assert np.isnan(derived_grid["grididx"].values[0, 0])
            assert int(np.isfinite(derived_grid["regidx"].values).sum()) == 2

        region_map = json.loads(region_map_path.read_text(encoding="utf-8"))
        assert region_map == {
            "n_regions": 2,
            "index_space": "native_region",
            "source_grid_file": "grid3_prior_coverage.nc",
            "native_regions": [10, 11],
            "region_map": {"0": [10], "1": [11]},
        }

        derived_config = yaml.safe_load(derived_config_path.read_text(encoding="utf-8"))
        assert derived_config["name"].endswith("_priorcov")
        assert derived_config["grid_file"] == "grid3_prior_coverage.nc"
        assert derived_config["prior_flux_grid_file"] == "grid3_prior_coverage.nc"
        assert (
            derived_config["region_map_file"]
            == "input_dir/grid/region_map_grid3_prior_coverage_native2.json"
        )
        assert derived_config["n_regions"] == 2
        assert derived_config["B_scale_static"] == base_config["B_scale_static"]
    finally:
        shutil.rmtree(workspace, ignore_errors=True)


def test_prepare_and_run_prior_coverage_raises_when_no_regions_are_available(
    monkeypatch,
):
    module = _load_module()
    workspace = _make_test_workspace("priorcov-no-regions")
    try:
        config_dir = workspace / "config"
        grid_dir = workspace / "input_dir" / "grid"
        prior_dir = workspace / "input_dir" / "priors"
        config_dir.mkdir(parents=True)
        grid_dir.mkdir(parents=True)
        prior_dir.mkdir(parents=True)

        prior_path = prior_dir / "prior_perturb.nc"
        grid_path = grid_dir / "grid3_new_regions_smooth.nc"
        base_config_path = (
            config_dir
            / "config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_center60.yml"
        )

        xr.Dataset(
            {"NEE": (["time", "lat", "lon"], np.array([[[1.0]]], dtype=float))},
            coords={"time": [0], "lat": [10.0], "lon": [100.0]},
        ).to_netcdf(prior_path)

        xr.Dataset(
            {
                "land": (["lat", "lon"], np.array([[0]], dtype=np.int64)),
                "grididx": (["lat", "lon"], np.array([[0]], dtype=np.int64)),
                "regidx": (["lat", "lon"], np.array([[7]], dtype=np.int64)),
            },
            coords={"lat": [10.0], "lon": [100.0]},
        ).to_netcdf(grid_path)

        base_config = {
            "name": "cara_fourdenvar_grid3_small_osse_2023_08_tunedb_corr_s500_b4_center60",
            "input_dir": str(workspace / "input_dir"),
            "prior_flux": str(prior_path),
            "grid_file": "grid3_new_regions_smooth.nc",
            "prior_flux_grid_file": "grid3_new_regions_smooth.nc",
            "region_map_file": "input_dir/grid/region_map_grid3_center60_native47.json",
            "n_regions": 47,
        }
        base_config_path.write_text(
            yaml.safe_dump(base_config, sort_keys=False), encoding="utf-8"
        )

        called = False

        def fake_run(*args, **kwargs):
            nonlocal called
            called = True

        monkeypatch.setattr(module.subprocess, "run", fake_run)

        with pytest.raises(ValueError, match="No native regions remain after cropping"):
            module.prepare_and_run_prior_coverage(base_config_path)

        assert called is False
        assert not (grid_dir / "grid3_prior_coverage.nc").exists()
        assert not (
            grid_dir / "region_map_grid3_prior_coverage_native0.json"
        ).exists()
        assert not (
            config_dir
            / "config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov.yml"
        ).exists()
    finally:
        shutil.rmtree(workspace, ignore_errors=True)


def test_prepare_and_run_prior_coverage_resolves_relative_paths_independent_of_cwd(
    monkeypatch,
):
    module = _load_module()
    workspace = _make_test_workspace("priorcov-relative-paths")
    try:
        project_root = workspace / "project"
        config_dir = project_root / "config" / "experiments"
        grid_dir = project_root / "input_dir" / "grid"
        prior_dir = project_root / "input_dir" / "priors"
        outside_cwd = workspace / "outside-cwd"
        config_dir.mkdir(parents=True)
        grid_dir.mkdir(parents=True)
        prior_dir.mkdir(parents=True)
        outside_cwd.mkdir(parents=True)

        prior_path = prior_dir / "prior_perturb.nc"
        grid_path = grid_dir / "grid3_new_regions_smooth.nc"
        base_config_path = (
            config_dir
            / "config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_center60.yml"
        )

        xr.Dataset(
            {
                "NEE": (
                    ["time", "lat", "lon"],
                    np.array([[[np.nan, 1.0], [2.0, np.nan]]], dtype=float),
                )
            },
            coords={"time": [0], "lat": [10.0, 20.0], "lon": [100.0, 200.0]},
        ).to_netcdf(prior_path)

        xr.Dataset(
            {
                "land": (["lat", "lon"], np.array([[0, 1], [1, 0]], dtype=np.int64)),
                "grididx": (
                    ["lat", "lon"],
                    np.array([[0, 1], [2, 3]], dtype=np.int64),
                ),
                "regidx": (
                    ["lat", "lon"],
                    np.array([[0, 10], [11, 12]], dtype=np.int64),
                ),
            },
            coords={"lat": [10.0, 20.0], "lon": [100.0, 200.0]},
        ).to_netcdf(grid_path)

        base_config = {
            "name": "cara_fourdenvar_grid3_small_osse_2023_08_tunedb_corr_s500_b4_center60",
            "input_dir": "input_dir",
            "prior_flux": "input_dir/priors/prior_perturb.nc",
            "grid_file": "grid3_new_regions_smooth.nc",
            "prior_flux_grid_file": "grid3_new_regions_smooth.nc",
            "region_map_file": "input_dir/grid/region_map_grid3_center60_native47.json",
            "n_regions": 47,
            "B_scale_static": 1.2e-07,
        }
        base_config_path.write_text(
            yaml.safe_dump(base_config, sort_keys=False), encoding="utf-8"
        )

        calls: list[tuple[list[str], bool, Path]] = []

        def fake_run(command, check, cwd):
            calls.append((command, check, Path(cwd)))

        monkeypatch.setattr(module.subprocess, "run", fake_run)

        original_cwd = Path.cwd()
        try:
            os.chdir(outside_cwd)
            relative_config_path = (
                Path("..")
                / "project"
                / "config"
                / "experiments"
                / base_config_path.name
            )
            result = module.prepare_and_run_prior_coverage(
                relative_config_path
            )
        finally:
            os.chdir(original_cwd)

        derived_config_path = (
            project_root
            / "config"
            / "config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov.yml"
        )
        derived_grid_path = grid_dir / "grid3_prior_coverage.nc"

        assert result["config_path"] == derived_config_path
        assert result["grid_path"] == derived_grid_path
        assert calls == [(result["command"], True, project_root)]
        assert result["command"] == [
            sys.executable,
            "src/run_inversion.py",
            "-c",
            "config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov.yml",
        ]

        derived_config = yaml.safe_load(derived_config_path.read_text(encoding="utf-8"))
        assert derived_config["input_dir"] == f"{project_root.joinpath('input_dir').as_posix()}/"
        assert derived_config["prior_flux"] == prior_path.resolve().as_posix()
    finally:
        shutil.rmtree(workspace, ignore_errors=True)


def _make_test_workspace(prefix: str) -> Path:
    workspace = REPO_ROOT / "tests" / ".tmp" / f"{prefix}-{uuid.uuid4().hex}"
    workspace.mkdir(parents=True, exist_ok=False)
    return workspace
