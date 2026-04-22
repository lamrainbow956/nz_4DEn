from __future__ import annotations

import numpy as np
import xarray as xr


def compute_prior_valid_bounds(prior_nee: xr.DataArray) -> dict[str, float]:
    missing_dims = {"lat", "lon"} - set(prior_nee.dims)
    if missing_dims:
        raise ValueError(
            f"Prior flux must include spatial dimensions: {sorted(missing_dims)}"
        )

    valid_mask = np.isfinite(prior_nee)
    other_dims = tuple(dim for dim in valid_mask.dims if dim not in {"lat", "lon"})
    if other_dims:
        valid_mask = valid_mask.any(dim=other_dims)

    lat_idx = np.where(valid_mask.any(dim="lon").values)[0]
    lon_idx = np.where(valid_mask.any(dim="lat").values)[0]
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
        if "grididx" in cropped:
            cropped["grididx"] = cropped["grididx"].where(cropped["land"] == 1)
        if "regidx" in cropped:
            cropped["regidx"] = cropped["regidx"].where(cropped["land"] == 1)
    return cropped


def build_cropped_native_region_map(
    cropped_grid: xr.Dataset, source_grid_file: str
) -> dict[str, object]:
    regidx = cropped_grid["regidx"].values
    land = cropped_grid["land"].values == 1
    native_ids = sorted(
        np.unique(regidx[land & np.isfinite(regidx)]).astype(int).tolist()
    )
    region_map = {str(i): [int(native_id)] for i, native_id in enumerate(native_ids)}
    return {
        "n_regions": len(native_ids),
        "index_space": "native_region",
        "source_grid_file": source_grid_file,
        "native_regions": native_ids,
        "region_map": region_map,
    }


def build_priorcov_config(
    base_config: dict[str, object],
    grid_file: str,
    region_map_file: str,
    n_regions: int,
) -> dict[str, object]:
    derived = dict(base_config)
    derived["name"] = f"{base_config['name']}_priorcov"
    derived["grid_file"] = grid_file
    derived["prior_flux_grid_file"] = grid_file
    derived["region_map_file"] = region_map_file
    derived["n_regions"] = int(n_regions)
    return derived
