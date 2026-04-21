import os
import shutil
import sys
import uuid
from pathlib import Path

import numpy as np
import xarray as xr


sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fourdenvar.cycling_fourdenvar import save_prior_flux_for_post_process


def _make_temp_dir():
    root = Path(r"E:\CARBON-NZ\tests\.tmp") / f"fourdenvar-output-{uuid.uuid4().hex}"
    root.mkdir(parents=True, exist_ok=True)
    return root


def test_scaled_prior_written_for_post_process():
    root = _make_temp_dir()
    try:
        prior_path = root / "prior_input.nc"
        true_path = root / "true_input.nc"
        output_dir = root

        xr.Dataset({"NEE": (["time", "grid"], np.array([[1.0, 2.0]]))}).to_netcdf(prior_path)
        xr.Dataset({"NEE": (["time", "grid"], np.array([[2.0, 4.0]]))}).to_netcdf(true_path)

        save_prior_flux_for_post_process(
            {
                "prior_flux": str(prior_path),
                "true_flux_path": str(true_path),
                "flux_scale": 2.0,
                "biosynthType": "Biome_CenW",
                "jacobian_file": "jacobian_test.nc",
                "use_regional_aggregation": True,
                "window_length": 6,
                "cycle_interval": 2,
            },
            str(output_dir),
        )

        written_prior = xr.open_dataset(output_dir / "prior_flux.nc")
        np.testing.assert_allclose(written_prior["NEE"].values, np.array([[2.0, 4.0]]))
        assert written_prior.attrs["flux_scale"] == 2.0
        assert written_prior.attrs["source_role"] == "assimilation_prior"
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_true_flux_written_unscaled():
    root = _make_temp_dir()
    try:
        prior_path = root / "prior_input.nc"
        true_path = root / "true_input.nc"
        output_dir = root

        xr.Dataset({"NEE": (["time", "grid"], np.array([[1.0, 2.0]]))}).to_netcdf(prior_path)
        xr.Dataset({"NEE": (["time", "grid"], np.array([[2.0, 4.0]]))}).to_netcdf(true_path)

        save_prior_flux_for_post_process(
            {
                "prior_flux": str(prior_path),
                "true_flux_path": str(true_path),
                "flux_scale": 2.0,
                "biosynthType": "Biome_CenW",
                "jacobian_file": "jacobian_test.nc",
                "use_regional_aggregation": True,
                "window_length": 6,
                "cycle_interval": 2,
            },
            str(output_dir),
        )

        written_true = xr.open_dataset(output_dir / "true_flux.nc")
        np.testing.assert_allclose(written_true["NEE"].values, np.array([[2.0, 4.0]]))
        assert written_true.attrs["flux_scale"] == 1.0
        assert written_true.attrs["source_role"] == "true_flux"
    finally:
        shutil.rmtree(root, ignore_errors=True)
