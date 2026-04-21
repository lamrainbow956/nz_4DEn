from __future__ import annotations

import numpy as np
import xarray as xr


def compute_prior_valid_bounds(prior_nee: xr.DataArray) -> dict[str, float]:
    valid_mask = np.isfinite(prior_nee.values).any(axis=0)
    lat_idx = np.where(valid_mask.any(axis=1))[0]
    lon_idx = np.where(valid_mask.any(axis=0))[0]
    if len(lat_idx) == 0 or len(lon_idx) == 0:
        raise ValueError("Prior flux has no finite spatial support")
    return {
        "lat_min": float(prior_nee["lat"].values[lat_idx[0]]),
        "lat_max": float(prior_nee["lat"].values[lat_idx[-1]]),
        "lon_min": float(prior_nee["lon"].values[lon_idx[0]]),
        "lon_max": float(prior_nee["lon"].values[lon_idx[-1]]),
    }


def crop_grid_to_prior_bounds(grid: xr.Dataset, bounds: dict[str, float]) -> xr.Dataset:
    in_lat = (grid["lat"] >= bounds["lat_min"]) & (grid["lat"] <= bounds["lat_max"])
    in_lon = (grid["lon"] >= bounds["lon_min"]) & (grid["lon"] <= bounds["lon_max"])
    cropped = grid.sel(lat=in_lat, lon=in_lon).copy()
    if "land" in cropped:
        outside_land = cropped["land"].values != 1
        if "grididx" in cropped:
            cropped["grididx"].values[outside_land] = np.nan
        if "regidx" in cropped:
            cropped["regidx"].values[outside_land] = np.nan
    return cropped
