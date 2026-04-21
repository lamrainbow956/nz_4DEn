import os
import sys
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import numpy as np
import xarray as xr
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from plotting import plot_all_common


def test_plot_all_common_skips_missing_artifacts_for_regional_cycling():
    tmp_root = Path.cwd() / "_codex_plotting_common_runtime"
    if tmp_root.exists():
        shutil.rmtree(tmp_root, ignore_errors=True)
    tmp_root.mkdir(parents=True, exist_ok=True)
    try:
        output_dir = tmp_root / "results"
        run_dir = output_dir / "test_run"
        run_dir.mkdir(parents=True)

        input_dir = tmp_root / "input"
        grid_dir = input_dir / "grid"
        regions_dir = input_dir / "regions"
        grid_dir.mkdir(parents=True)
        regions_dir.mkdir(parents=True)

        grid = xr.Dataset(
            {
                "land": (["lat", "lon"], np.ones((4, 4))),
            },
            coords={
                "lat": np.linspace(-47, -34, 4),
                "lon": np.linspace(115, 125, 4),
            },
        )
        grid.to_netcdf(grid_dir / "grid.nc")

        with open(regions_dir / "config_regions.yml", "w", encoding="utf-8") as handle:
            yaml.safe_dump({"region_name": [f"Region_{i}" for i in range(1, 16)]}, handle)

        prior_flux_monthly_reg = xr.Dataset(
            {"NEE": (["reg"], np.random.rand(15) * 4 - 2)},
            coords={"reg": np.arange(15)},
        )
        post_flux_monthly_reg = xr.Dataset(
            {"NEE": (["reg"], np.random.rand(15) * 4 - 2)},
            coords={"reg": np.arange(15)},
        )
        prior_flux_reg = xr.Dataset(
            {
                "NEE": (["time", "reg"], np.random.rand(24, 15) * 4 - 2),
                "hour": (["time"], np.arange(24)),
            },
            coords={"time": np.arange(24), "reg": np.arange(15)},
        )
        post_flux_reg = xr.Dataset(
            {
                "NEE": (["time", "reg"], np.random.rand(24, 15) * 4 - 2),
                "hour": (["time"], np.arange(24)),
            },
            coords={"time": np.arange(24), "reg": np.arange(15)},
        )

        prior_flux_monthly_reg.to_netcdf(run_dir / "prior_flux_monthly_reg.nc")
        post_flux_monthly_reg.to_netcdf(run_dir / "post_flux_monthly_reg.nc")
        prior_flux_reg.to_netcdf(run_dir / "prior_flux_reg.nc")
        post_flux_reg.to_netcdf(run_dir / "post_flux_reg.nc")

        config = {
            "output_dir": str(output_dir),
            "name": "test_run",
            "input_dir": str(input_dir),
        }

        plot_all_common(config, "fourdenvar")

        regional_diurnal = (
            run_dir / "plots" / "00_common" / "regional" / "region_diurnal_cycle.png"
        )
        flux_map = (
            run_dir / "plots" / "00_common" / "flux_maps" / "prior_flux_monthly.png"
        )

        assert regional_diurnal.exists()
        assert os.path.getsize(regional_diurnal) > 0
        assert not flux_map.exists()
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
