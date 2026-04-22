from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import xarray as xr
import yaml


SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = SCRIPT_PATH.parent.parent
DEFAULT_BASE_CONFIG_PATH = REPO_ROOT / "config" / (
    "config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_center60.yml"
)
DERIVED_GRID_FILENAME = "grid3_prior_coverage.nc"
DERIVED_CONFIG_FILENAME = (
    "config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov.yml"
)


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
    base_config_path: Path | str | None = None,
) -> dict[str, object]:
    derived = dict(base_config)
    derived["name"] = f"{base_config['name']}_priorcov"
    derived["grid_file"] = grid_file
    derived["prior_flux_grid_file"] = grid_file
    derived["region_map_file"] = region_map_file
    derived["n_regions"] = int(n_regions)
    if base_config_path is not None:
        for key in ("workflow_dir", "input_dir", "output_dir"):
            if key in derived and derived[key]:
                derived[key] = format_runtime_path(
                    resolve_config_path(str(derived[key]), base_config_path),
                    is_dir=True,
                )
        for key in ("prior_flux", "true_flux_path"):
            if key in derived and derived[key]:
                derived[key] = format_runtime_path(
                    resolve_config_path(str(derived[key]), base_config_path)
                )
    return derived


def build_run_command(config_path: str) -> list[str]:
    return [sys.executable, "src/run_inversion.py", "-c", config_path]


def read_base_config(config_path: Path | str) -> dict[str, object]:
    with Path(config_path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def resolve_repo_root(config_path: Path | str) -> Path:
    resolved_config = Path(config_path).resolve()
    for ancestor in (resolved_config.parent, *resolved_config.parents):
        if ancestor.name == "config":
            return ancestor.parent
    return resolved_config.parent.parent


def resolve_config_path(path_value: Path | str, config_path: Path | str) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path

    repo_root = resolve_repo_root(config_path)
    config_dir = Path(config_path).resolve().parent
    candidate = config_dir / path
    if candidate.exists():
        return candidate
    return repo_root / path


def format_runtime_path(path: Path | str, *, is_dir: bool = False) -> str:
    formatted = Path(path).resolve().as_posix()
    if is_dir:
        return f"{formatted.rstrip('/')}/"
    return formatted


def build_output_paths(
    base_config_path: Path | str, n_regions: int
) -> dict[str, Path | str]:
    repo_root = resolve_repo_root(base_config_path)
    grid_dir = repo_root / "input_dir" / "grid"
    config_dir = repo_root / "config"
    region_map_name = f"region_map_grid3_prior_coverage_native{n_regions}.json"
    return {
        "grid_path": grid_dir / DERIVED_GRID_FILENAME,
        "grid_file": DERIVED_GRID_FILENAME,
        "region_map_path": grid_dir / region_map_name,
        "region_map_file": f"input_dir/grid/{region_map_name}",
        "config_path": config_dir / DERIVED_CONFIG_FILENAME,
    }


def write_outputs(
    cropped_grid: xr.Dataset,
    region_map_payload: dict[str, object],
    derived_config: dict[str, object],
    output_paths: dict[str, Path | str],
) -> None:
    grid_path = Path(output_paths["grid_path"])
    region_map_path = Path(output_paths["region_map_path"])
    config_path = Path(output_paths["config_path"])
    for path in (grid_path.parent, region_map_path.parent, config_path.parent):
        path.mkdir(parents=True, exist_ok=True)

    cropped_grid.to_netcdf(grid_path)
    region_map_path.write_text(
        json.dumps(region_map_payload, indent=2),
        encoding="utf-8",
    )
    config_path.write_text(
        yaml.safe_dump(derived_config, sort_keys=False),
        encoding="utf-8",
    )


def prepare_and_run_prior_coverage(
    base_config_path: Path | str = DEFAULT_BASE_CONFIG_PATH,
) -> dict[str, Path | list[str]]:
    base_config_path = Path(base_config_path).resolve()
    repo_root = resolve_repo_root(base_config_path)
    base_config = read_base_config(base_config_path)

    prior_flux_path = resolve_config_path(str(base_config["prior_flux"]), base_config_path)
    with xr.open_dataset(prior_flux_path) as prior_ds:
        bounds = compute_prior_valid_bounds(prior_ds["NEE"])

    input_dir_path = resolve_config_path(str(base_config["input_dir"]), base_config_path)
    grid_path = input_dir_path / "grid" / str(base_config["grid_file"])
    with xr.open_dataset(grid_path) as grid_ds:
        cropped_grid = crop_grid_to_prior_bounds(grid_ds, bounds)

    output_paths = build_output_paths(base_config_path, 0)
    region_map_payload = build_cropped_native_region_map(
        cropped_grid, str(output_paths["grid_file"])
    )
    if int(region_map_payload["n_regions"]) == 0:
        raise ValueError("No native regions remain after cropping")

    output_paths = build_output_paths(
        base_config_path, int(region_map_payload["n_regions"])
    )
    derived_config = build_priorcov_config(
        base_config,
        str(output_paths["grid_file"]),
        str(output_paths["region_map_file"]),
        int(region_map_payload["n_regions"]),
        base_config_path,
    )

    write_outputs(cropped_grid, region_map_payload, derived_config, output_paths)

    config_relpath = output_paths["config_path"].relative_to(repo_root).as_posix()
    command = build_run_command(config_relpath)
    subprocess.run(command, check=True, cwd=repo_root)
    return {
        "grid_path": Path(output_paths["grid_path"]),
        "region_map_path": Path(output_paths["region_map_path"]),
        "config_path": Path(output_paths["config_path"]),
        "command": command,
    }


def main() -> None:
    prepare_and_run_prior_coverage()


if __name__ == "__main__":
    main()
