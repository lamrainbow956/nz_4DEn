import os
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from plotting.timeseries import (
    plot_nz_timeseries,
    plot_nz_uncertainty_timeseries,
    plot_observation_timeseries,
    plot_true_prior_post_concentration_timeseries,
)


def _make_runtime(tmp_root: Path):
    output_dir = tmp_root / "results"
    run_dir = output_dir / "test_run_2023_08"
    run_dir.mkdir(parents=True, exist_ok=True)

    import pandas as pd

    dates = pd.date_range("2023-08-01", periods=31, freq="D")
    xr.Dataset({"NEE": (["t"], np.random.rand(31) * 4 - 2), "t": (["t"], dates)}).to_netcdf(
        run_dir / "prior_flux_daily_nz.nc"
    )
    xr.Dataset({"NEE": (["t"], np.random.rand(31) * 4 - 2), "t": (["t"], dates)}).to_netcdf(
        run_dir / "post_flux_daily_nz.nc"
    )
    xr.Dataset({"NEE_unc": (["nz", "t"], np.random.rand(1, 31) * 2), "t": (["t"], dates)}).to_netcdf(
        run_dir / "prior_error_sd_daily_nz.nc"
    )
    xr.Dataset({"NEE_unc": (["nz", "t"], np.random.rand(1, 31)), "t": (["t"], dates)}).to_netcdf(
        run_dir / "post_error_sd_daily_nz.nc"
    )

    obs_times = pd.date_range("2023-08-01", periods=24, freq="h")
    common_coords = {"station": ["YC", "HXW"], "obs_time": obs_times}

    xr.Dataset(
        {
            "dat_X": (["station", "obs_time"], np.random.rand(2, 24) * 10),
            "dat_C": (["station", "obs_time"], np.random.rand(2, 24) * 0.01),
        },
        coords=common_coords,
    ).to_netcdf(run_dir / "observations.nc")
    xr.Dataset(
        {
            "dat_X": (["station", "obs_time"], np.random.rand(2, 24) * 10),
            "dat_C": (["station", "obs_time"], np.random.rand(2, 24) * 0.01),
        },
        coords=common_coords,
    ).to_netcdf(run_dir / "prior_observations.nc")
    xr.Dataset(
        {
            "dat_X": (["station", "obs_time"], np.random.rand(2, 24) * 10),
            "dat_C": (["station", "obs_time"], np.random.rand(2, 24) * 0.01),
        },
        coords=common_coords,
    ).to_netcdf(run_dir / "post_observations.nc")
    xr.Dataset(
        {
            "dat_X": (["station", "obs_time"], np.random.rand(2, 24) * 10),
            "dat_C": (["station", "obs_time"], np.random.rand(2, 24) * 0.01),
        },
        coords=common_coords,
    ).to_netcdf(run_dir / "true_observations.nc")

    return {"output_dir": str(output_dir), "name": "test_run_2023_08"}


def test_plotting_timeseries_helpers_generate_png_outputs():
    tmp_root = Path.cwd() / "_codex_plotting_timeseries_runtime"
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)

    try:
        config = _make_runtime(tmp_root)

        nz_png = tmp_root / "nz_timeseries_test.png"
        nz_unc_png = tmp_root / "nz_unc_test.png"
        obs_png = tmp_root / "obs_timeseries_test.png"
        conc_png = tmp_root / "true_prior_post_conc.png"

        plot_nz_timeseries(config, output_path=str(nz_png))
        plot_nz_uncertainty_timeseries(config, output_path=str(nz_unc_png))
        plot_observation_timeseries(config, output_path=str(obs_png))
        plot_true_prior_post_concentration_timeseries(config, output_path=str(conc_png))

        assert nz_png.exists()
        assert nz_png.stat().st_size > 0
        assert nz_unc_png.exists()
        assert nz_unc_png.stat().st_size > 0
        assert obs_png.exists()
        assert obs_png.stat().st_size > 0
        assert conc_png.exists()
        assert conc_png.stat().st_size > 0
    finally:
        shutil.rmtree(tmp_root)
