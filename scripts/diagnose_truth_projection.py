"""Offline diagnostic for truth projection into the configured regional state."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _json_float(value):
    value = float(value)
    if not np.isfinite(value):
        return None
    return value


def compute_projection_metrics(true, projected) -> dict:
    """Return JSON-safe fit metrics for paired finite values."""
    true = np.asarray(true, dtype=float).reshape(-1)
    projected = np.asarray(projected, dtype=float).reshape(-1)
    if true.shape != projected.shape:
        raise ValueError(f"true and projected must have matching shapes, got {true.shape} and {projected.shape}")

    valid = np.isfinite(true) & np.isfinite(projected)
    n_values = int(np.count_nonzero(valid))
    if n_values == 0:
        return {
            "rmse": None,
            "mae": None,
            "bias": None,
            "correlation": None,
            "n_values": 0,
        }

    true_valid = true[valid]
    projected_valid = projected[valid]
    residual = projected_valid - true_valid
    correlation = None
    if n_values >= 2 and np.nanstd(true_valid) > 0.0 and np.nanstd(projected_valid) > 0.0:
        correlation = _json_float(np.corrcoef(true_valid, projected_valid)[0, 1])

    return {
        "rmse": _json_float(np.sqrt(np.mean(residual**2))),
        "mae": _json_float(np.mean(np.abs(residual))),
        "bias": _json_float(np.mean(residual)),
        "correlation": correlation,
        "n_values": n_values,
    }


def summarize_station_metrics(stations, true, projected) -> dict:
    """Group projection metrics by station label."""
    stations = np.asarray(stations).reshape(-1)
    true = np.asarray(true, dtype=float).reshape(-1)
    projected = np.asarray(projected, dtype=float).reshape(-1)
    if not (stations.shape == true.shape == projected.shape):
        raise ValueError(
            "stations, true, and projected must have matching 1D shapes, "
            f"got {stations.shape}, {true.shape}, {projected.shape}"
        )

    station_metrics = {}
    for station in sorted({str(value) for value in stations}):
        mask = stations.astype(str) == station
        station_metrics[station] = compute_projection_metrics(true[mask], projected[mask])

    return {"station_metrics": station_metrics, "n_stations": int(len(station_metrics))}


def summarize_cycle_metrics(cycles, true, projected) -> dict:
    cycles = np.asarray(cycles).reshape(-1)
    true = np.asarray(true, dtype=float).reshape(-1)
    projected = np.asarray(projected, dtype=float).reshape(-1)
    if not (cycles.shape == true.shape == projected.shape):
        raise ValueError(
            "cycles, true, and projected must have matching 1D shapes, "
            f"got {cycles.shape}, {true.shape}, {projected.shape}"
        )

    cycle_metrics = {}
    for cycle in sorted({str(value) for value in cycles}):
        mask = cycles.astype(str) == cycle
        cycle_metrics[cycle] = compute_projection_metrics(true[mask], projected[mask])
    return {"cycle_metrics": cycle_metrics, "n_cycles": int(len(cycle_metrics))}


def load_config(path: Path) -> dict:
    import yaml

    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _run_dir_from_config(config: dict) -> Path:
    output_dir = config.get("output_dir")
    name = config.get("name")
    if not output_dir or not name:
        raise ValueError("Config must define output_dir and name, or pass --result-dir")
    return Path(output_dir) / str(name)


def _first_existing(paths: Iterable[Path]) -> Path | None:
    for path in paths:
        if path.exists():
            return path
    return None


def _data_var(dataset, preferred=("dat_X", "y", "y_obs", "NEE", "flux")):
    for name in preferred:
        if name in dataset.data_vars:
            return dataset[name]
    if not dataset.data_vars:
        raise ValueError("Dataset has no data variables")
    return next(iter(dataset.data_vars.values()))


def _flatten_observation_dataset(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import xarray as xr

    with xr.open_dataset(path) as dataset:
        data_array = _observation_vector_order(_data_var(dataset)).load()
        values = np.asarray(data_array.values, dtype=float).reshape(-1)
        stations = _station_labels(data_array)
        times = _time_labels(data_array)
    return values, stations, times


def _observation_vector_order(data_array):
    """Return observations in time/bucket-major order with station fastest."""
    dims = list(data_array.dims)
    if "station" not in dims:
        return data_array

    time_dims = [name for name in ("obs_time", "time", "observation") if name in dims]
    if not time_dims:
        return data_array

    time_dim = time_dims[0]
    ordered_dims = [dim for dim in dims if dim not in (time_dim, "station")]
    ordered_dims.extend([time_dim, "station"])
    return data_array.transpose(*ordered_dims)


def _station_labels(data_array) -> np.ndarray:
    if "station" not in data_array.dims:
        return np.array(["unknown"] * data_array.size, dtype=object)
    station_values = np.asarray(data_array["station"].values).astype(str)
    axis = data_array.dims.index("station")
    shape = [1] * data_array.ndim
    shape[axis] = station_values.size
    return np.broadcast_to(station_values.reshape(shape), data_array.shape).reshape(-1)


def _time_labels(data_array) -> np.ndarray:
    for dim_name in ("obs_time", "time", "observation"):
        if dim_name in data_array.dims:
            coord = np.asarray(data_array[dim_name].values).astype(str)
            axis = data_array.dims.index(dim_name)
            shape = [1] * data_array.ndim
            shape[axis] = coord.size
            return np.broadcast_to(coord.reshape(shape), data_array.shape).reshape(-1)
    return np.arange(data_array.size).astype(str)


def _discover_observation_product(run_dir: Path, names: Iterable[str]) -> Path:
    search_roots = [run_dir, run_dir / "results"]
    path = _first_existing(root / name for root in search_roots for name in names)
    if path is None:
        tried = ", ".join(names)
        raise FileNotFoundError(f"Could not find required observation product under {run_dir}; tried {tried}")
    return path


def _discover_flux_product(config: dict, run_dir: Path) -> Path:
    configured = (
        config.get("true_flux_path")
        or config.get("true_flux")
        or config.get("biosynth_flux")
        or config.get("synthetic_flux")
    )
    candidates = []
    if configured:
        candidates.append(Path(configured))
    for root in (run_dir, run_dir / "results"):
        candidates.extend(
            [
                root / "true_flux_reg.nc",
                root / "true_flux.nc",
                root / "true_flux_monthly_reg.nc",
            ]
        )
    path = _first_existing(candidates)
    if path is None:
        raise FileNotFoundError(
            "Could not find true flux product. Configure true_flux or provide true_flux_reg.nc/true_flux.nc in the run directory."
        )
    return path


def _load_projected_truth_observations(config: dict, run_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    try:
        return _compute_projected_truth_observations(config, run_dir)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            "Could not recompute projected truth observations with the current hourly-native S/H/A semantics. "
            f"Missing required input: {exc}"
        ) from exc


def _station_comparison_summaries(stations, true_y, observed_y, projected_y) -> dict:
    return {
        "projected_vs_true": summarize_station_metrics(stations, true_y, projected_y),
        "projected_vs_observed": summarize_station_metrics(stations, observed_y, projected_y),
    }


def _cycle_comparison_summaries(cycles, true_y, observed_y, projected_y) -> dict:
    return {
        "projected_vs_true": summarize_cycle_metrics(cycles, true_y, projected_y),
        "projected_vs_observed": summarize_cycle_metrics(cycles, observed_y, projected_y),
    }


def _compute_projected_truth_observations(config: dict, run_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    projected_cycles = _compute_projected_truth_by_cycle(config, run_dir)
    values = np.concatenate([item["values"] for item in projected_cycles])
    stations = np.concatenate([item["stations"] for item in projected_cycles])
    cycles = np.concatenate([item["cycles"] for item in projected_cycles])
    return values, stations, cycles


def _compute_projected_truth_by_cycle(config: dict, run_dir: Path) -> list[dict]:
    from fourdenvar.cycling_fourdenvar import (
        build_late_temporal_cycle_operator,
        build_cycle_prior_native,
        build_region_shape_operator_for_cycle,
        compute_cycle_hours,
        get_jacobian_start_date,
        get_n_time_steps,
    )
    from fourdenvar.hourly_native_response import build_hourly_native_response_source_for_cycle
    from fourdenvar.late_temporal_aggregation import build_cycle_observation_aggregation_matrix

    cycle_dirs = sorted(path for path in run_dir.glob("cycle_*") if path.is_dir())
    if not cycle_dirs:
        raise FileNotFoundError(
            f"No cycle_* directories found under {run_dir}. Cannot recompute projected truth with hourly-native S/H/A semantics."
        )

    n_time_steps = get_n_time_steps(config)
    truth_path = _discover_flux_product(config, run_dir)
    output = []
    for cycle_dir in cycle_dirs:
        cycle_idx = int(cycle_dir.name.split("_")[-1])
        cycle_hours = compute_cycle_hours(cycle_idx, config, n_time_steps)
        x_prior_native = build_cycle_prior_native(cycle_hours, config)
        regional_truth = _regional_truth_state_for_cycle(truth_path, cycle_hours, config)
        shape_operator = build_region_shape_operator_for_cycle(cycle_hours, config)
        hourly_operator = build_hourly_native_response_source_for_cycle(
            config=config,
            cycle_hours=cycle_hours,
            jacobian_start_date=get_jacobian_start_date(config),
            native_state_flux=x_prior_native.flux,
            state_times=_cycle_state_times(cycle_hours, config),
            dilution_dir=config.get("dilution_dir"),
        )
        n_hourly_obs = np.asarray(hourly_operator).shape[0]
        n_stations = np.asarray(hourly_operator).shape[1] if np.asarray(hourly_operator).ndim >= 3 else 1
        aggregation = build_cycle_observation_aggregation_matrix(
            obs_hours=cycle_hours[:n_hourly_obs],
            sub_daily_agg=config.get("sub_daily_agg", config.get("obs_agg", "3h")),
            n_stations=n_stations,
            reduction=config.get("obs_aggregation_reduction", "sum"),
        )
        operator = build_late_temporal_cycle_operator(hourly_operator, aggregation, shape_operator)
        projected = operator @ regional_truth.reshape(-1)
        output.append(
            {
                "values": np.asarray(projected, dtype=float).reshape(-1),
                "stations": np.tile(np.arange(n_stations).astype(str), projected.size // n_stations),
                "cycles": np.array([cycle_dir.name] * projected.size, dtype=object),
            }
        )
    return output


def _cycle_state_times(cycle_hours, config):
    from fourdenvar.cycling_fourdenvar import get_cycle_state_times

    return np.asarray(get_cycle_state_times(cycle_hours, config), dtype="datetime64[ns]")


def _regional_truth_state_for_cycle(path: Path, cycle_hours, config: dict) -> np.ndarray:
    import xarray as xr
    from fourdenvar.cycling_fourdenvar import build_cycle_prior_native
    from utils.regional_aggregation import aggregate_flux_to_regions, resolve_flux_aggregation_method

    x_prior_native = build_cycle_prior_native(cycle_hours, config)
    state_times = np.asarray(x_prior_native.time_coords, dtype="datetime64[ns]")
    n_regions = len(config.get("region_map", {}))
    if n_regions <= 0:
        raise ValueError("Config must contain region_map to project truth into the configured regional state space")

    with xr.open_dataset(path) as dataset:
        data_array = _data_var(dataset, preferred=("NEE", "flux")).load()
        if "time" not in data_array.dims:
            raise ValueError(f"True flux product {path} must include a time dimension")
        if np.issubdtype(np.asarray(data_array["time"].values).dtype, np.datetime64):
            selected = data_array.sel(time=state_times, method="nearest")
        else:
            selected = data_array.isel(time=slice(0, len(state_times)))
        values = np.asarray(selected.values, dtype=float)

    if values.ndim == 2 and values.shape[1] == n_regions:
        return values
    if values.ndim == 2:
        return aggregate_flux_to_regions(
            values,
            config["region_map"],
            n_regions,
            config.get("region_areas"),
            resolve_flux_aggregation_method(config),
        )
    raise ValueError(
        f"True flux product {path} has shape {values.shape}. Provide a time,grid regional/native product; "
        "lat/lon truth projection is intentionally not inferred here."
    )


def _write_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _write_timeseries_png(true, observed, projected, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(projected))
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(x, true, label="true y", linewidth=1.4)
    ax.plot(x, observed, label="observed y", linewidth=1.0, alpha=0.7)
    ax.plot(x, projected, label="projected-truth y", linewidth=1.2)
    ax.set_xlabel("Observation index")
    ax.set_ylabel("Mole fraction")
    ax.set_title("Projected truth observation fit")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _validate_observation_lengths(true_y, observed_y, projected_y, projected_stations, cycles) -> None:
    lengths = {
        "true_observations": int(np.asarray(true_y).size),
        "observations": int(np.asarray(observed_y).size),
        "projected_truth_observations": int(np.asarray(projected_y).size),
        "projected_stations": int(np.asarray(projected_stations).size),
        "cycles": int(np.asarray(cycles).size),
    }
    if lengths["true_observations"] == 0:
        raise ValueError("No observation values found for truth projection diagnostic")
    if len(set(lengths.values())) != 1:
        details = ", ".join(f"{name}={length}" for name, length in lengths.items())
        raise ValueError(
            "Observation length mismatch for truth projection diagnostic; refusing implicit min-prefix alignment. "
            f"Lengths: {details}"
        )


def _resolve_summary_stations(true_stations, observed_stations, projected_stations) -> np.ndarray:
    true_stations = np.asarray(true_stations).reshape(-1)
    observed_stations = np.asarray(observed_stations).reshape(-1)
    projected_stations = np.asarray(projected_stations).reshape(-1)
    if true_stations.size and observed_stations.size and np.array_equal(true_stations.astype(str), observed_stations.astype(str)):
        return true_stations
    if true_stations.size and not np.all(true_stations.astype(str) == "unknown"):
        return true_stations
    if observed_stations.size and not np.all(observed_stations.astype(str) == "unknown"):
        return observed_stations
    return projected_stations


def run_diagnostic(config_path: Path, result_dir: Path | None = None) -> dict:
    config = load_config(config_path)
    run_dir = Path(result_dir) if result_dir is not None else _run_dir_from_config(config)

    true_path = _discover_observation_product(run_dir, ("true_observations.nc",))
    observed_path = _discover_observation_product(run_dir, ("observations.nc",))
    true_y, stations, _ = _flatten_observation_dataset(true_path)
    observed_y, observed_stations, _ = _flatten_observation_dataset(observed_path)
    projected_y, projected_stations, cycles = _load_projected_truth_observations(config, run_dir)

    _validate_observation_lengths(true_y, observed_y, projected_y, projected_stations, cycles)
    stations = _resolve_summary_stations(stations, observed_stations, projected_stations)

    metrics = {
        "all_metrics": {
            "projected_truth_vs_true_y": compute_projection_metrics(true_y, projected_y),
            "projected_truth_vs_observed_y": compute_projection_metrics(observed_y, projected_y),
            "true_y_vs_observed_y": compute_projection_metrics(observed_y, true_y),
        },
        "station_summaries": _station_comparison_summaries(stations, true_y, observed_y, projected_y),
        "cycle_summaries": _cycle_comparison_summaries(cycles, true_y, observed_y, projected_y),
        "artifacts": {
            "run_dir": str(run_dir),
            "true_observations": str(true_path),
            "observations": str(observed_path),
        },
    }

    output_dir = run_dir / "results"
    _write_json(metrics, output_dir / "truth_projection_diagnostics.json")
    _write_timeseries_png(true_y, observed_y, projected_y, output_dir / "truth_projection_timeseries.png")
    return metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Project true flux into configured regional state space and compare Hx against y."
    )
    parser.add_argument("config", nargs="?", type=Path, help="Redesigned OSSE YAML config")
    parser.add_argument("--config", dest="config_option", type=Path, help="Redesigned OSSE YAML config")
    parser.add_argument("--result-dir", type=Path, help="Override config output_dir/name run directory")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    config_path = args.config_option or args.config
    if config_path is None:
        raise SystemExit("A config path is required as a positional argument or --config")
    metrics = run_diagnostic(config_path, args.result_dir)
    print(
        "Wrote truth projection diagnostics for "
        f"{metrics['all_metrics']['projected_truth_vs_true_y']['n_values']} observations"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
