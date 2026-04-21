import os
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from plotting.flux_maps import (
    plot_post_flux_monthly,
    plot_prior_flux_monthly,
    plot_uncertainty_reduction_monthly,
)


def test_flux_map_plotters_generate_png_outputs():
    tmp_root = Path.cwd() / "_codex_plotting_flux_maps_runtime"
    if tmp_root.exists():
        shutil.rmtree(tmp_root, ignore_errors=True)
    tmp_root.mkdir(parents=True, exist_ok=True)

    try:
        output_dir = tmp_root / "results"
        run_dir = output_dir / "test_run_2023_08"
        run_dir.mkdir(parents=True)

        input_dir = tmp_root / "input"
        grid_dir = input_dir / "grid"
        grid_dir.mkdir(parents=True)

        grid = xr.Dataset(
            {
                "land": (["lat", "lon"], np.ones((10, 10))),
            },
            coords={
                "lat": np.linspace(-47, -34, 10),
                "lon": np.linspace(115, 125, 10),
            },
        )
        grid.to_netcdf(grid_dir / "grid.nc")

        xr.Dataset(
            {"NEE": (["lat", "lon"], np.random.rand(10, 10) * 4 - 2)}
        ).to_netcdf(run_dir / "prior_flux_monthly_lat_lon.nc")

        xr.Dataset(
            {"NEE": (["lat", "lon"], np.random.rand(10, 10) * 4 - 2)}
        ).to_netcdf(run_dir / "post_flux_monthly_lat_lon.nc")

        xr.Dataset(
            {"NEE_unc": (["lat", "lon"], np.random.rand(10, 10) * 10)}
        ).to_netcdf(run_dir / "prior_error_sd_monthly_lat_lon.nc")

        xr.Dataset(
            {"NEE_unc": (["lat", "lon"], np.random.rand(10, 10) * 5)}
        ).to_netcdf(run_dir / "post_error_sd_monthly_lat_lon.nc")

        config = {
            "output_dir": str(output_dir),
            "name": "test_run_2023_08",
            "input_dir": str(input_dir),
        }

        prior_png = tmp_root / "prior_test.png"
        post_png = tmp_root / "post_test.png"
        unc_png = tmp_root / "unc_test.png"

        plot_prior_flux_monthly(config, output_path=str(prior_png))
        plot_post_flux_monthly(config, output_path=str(post_png))
        plot_uncertainty_reduction_monthly(config, output_path=str(unc_png))

        assert prior_png.exists()
        assert prior_png.stat().st_size > 0
        assert post_png.exists()
        assert post_png.stat().st_size > 0
        assert unc_png.exists()
        assert unc_png.stat().st_size > 0
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
