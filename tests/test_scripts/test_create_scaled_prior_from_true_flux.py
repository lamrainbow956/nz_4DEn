from pathlib import Path
import sys

import numpy as np
import pytest
import xarray as xr

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from create_scaled_prior_from_true_flux import create_scaled_prior  # noqa: E402


def test_create_scaled_prior_scales_nee_and_preserves_coordinates(tmp_path):
    true_flux = tmp_path / "true_flux.nc"
    output = tmp_path / "prior_half.nc"
    ds = xr.Dataset(
        data_vars={
            "NEE": (
                ("time", "lat", "lon"),
                np.array([[[2.0, -4.0], [6.0, -8.0]]]),
                {"units": "mol C m-2 s-1"},
            )
        },
        coords={"time": [0], "lat": [10.0, 11.0], "lon": [100.0, 101.0]},
        attrs={"flux_scale": 99.0, "osse_truth_design": "unit-test"},
    )
    ds.to_netcdf(true_flux)

    create_scaled_prior(true_flux, output, scale=0.5)

    with xr.open_dataset(output) as prior:
        np.testing.assert_allclose(prior["NEE"].values, ds["NEE"].values * 0.5)
        np.testing.assert_allclose(prior["lat"].values, ds["lat"].values)
        assert prior["NEE"].attrs["units"] == "mol C m-2 s-1"
        assert prior.attrs["source_role"] == "assimilation_prior"
        assert prior.attrs["prior_scale"] == 0.5
        assert "flux_scale" not in prior.attrs


def test_create_scaled_prior_rejects_non_positive_scale(tmp_path):
    with pytest.raises(ValueError, match="positive"):
        create_scaled_prior(tmp_path / "true.nc", tmp_path / "prior.nc", scale=0)
