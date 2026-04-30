import argparse
import json
from pathlib import Path

import numpy as np
import xarray as xr
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
BASELINE_CONFIG = (
    REPO_ROOT
    / "config"
    / "config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_redesigned_osse.yml"
)
MEANSTATE_CONFIG = (
    REPO_ROOT
    / "config"
    / "config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_redesigned_osse_meanstate.yml"
)


def _json_float(value):
    value = float(value)
    return value if np.isfinite(value) else None


def metrics(predicted, truth):
    predicted = np.asarray(predicted, dtype=float).reshape(-1)
    truth = np.asarray(truth, dtype=float).reshape(-1)
    if predicted.shape != truth.shape:
        raise ValueError(f"shape mismatch: predicted {predicted.shape}, truth {truth.shape}")

    mask = np.isfinite(predicted) & np.isfinite(truth)
    predicted = predicted[mask]
    truth = truth[mask]
    if predicted.size == 0:
        return {"n": 0, "rmse": None, "mae": None, "bias": None, "corr": None}

    diff = predicted - truth
    corr = None
    if predicted.size > 1 and np.nanstd(predicted) > 0.0 and np.nanstd(truth) > 0.0:
        corr = _json_float(np.corrcoef(predicted, truth)[0, 1])

    return {
        "n": int(predicted.size),
        "rmse": _json_float(np.sqrt(np.mean(diff**2))),
        "mae": _json_float(np.mean(np.abs(diff))),
        "bias": _json_float(np.mean(diff)),
        "corr": corr,
    }


def load_data_array(result_dir, filename, var_name):
    path = Path(result_dir) / filename
    if not path.exists():
        raise FileNotFoundError(f"missing required result file: {path}")

    with xr.open_dataset(path) as ds:
        if var_name in ds:
            return ds[var_name].load()
        available = ", ".join(ds.data_vars)
        raise ValueError(
            f"expected variable {var_name!r} not found in {path}; available: {available}"
        )


def align_and_metrics(predicted, truth):
    predicted_aligned, truth_aligned = xr.align(predicted, truth, join="exact")
    if predicted_aligned.dims != truth_aligned.dims:
        raise ValueError(
            "dimension order mismatch after coordinate alignment: "
            f"predicted {predicted_aligned.dims}, truth {truth_aligned.dims}"
        )
    if predicted_aligned.shape != truth_aligned.shape:
        raise ValueError(
            f"shape mismatch after alignment: predicted {predicted_aligned.shape}, truth {truth_aligned.shape}"
        )
    return metrics(predicted_aligned.values, truth_aligned.values)


def load_config(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def result_dir_from_config(path):
    config = load_config(path)
    output_dir = Path(config["output_dir"])
    result_name = f"{config['name']}_2023_08"
    return output_dir / result_name


def summarize_case(result_dir):
    result_dir = Path(result_dir)
    true_flux = load_data_array(result_dir, "true_flux_monthly_lat_lon.nc", "NEE")
    prior_flux = load_data_array(result_dir, "prior_flux_monthly_lat_lon.nc", "NEE")
    post_flux = load_data_array(result_dir, "post_flux_monthly_lat_lon.nc", "NEE")
    true_obs = load_data_array(result_dir, "true_observations.nc", "dat_X")
    prior_obs = load_data_array(result_dir, "prior_observations.nc", "dat_X")
    post_obs = load_data_array(result_dir, "post_observations.nc", "dat_X")

    return {
        "result_dir": str(result_dir),
        "monthly_flux": {
            "prior_vs_true": align_and_metrics(prior_flux, true_flux),
            "post_vs_true": align_and_metrics(post_flux, true_flux),
            "prior_mean_abs": _json_float(np.nanmean(np.abs(prior_flux.values))),
            "post_mean_abs": _json_float(np.nanmean(np.abs(post_flux.values))),
            "true_mean_abs": _json_float(np.nanmean(np.abs(true_flux.values))),
        },
        "observations": {
            "prior_vs_true": align_and_metrics(prior_obs, true_obs),
            "post_vs_true": align_and_metrics(post_obs, true_obs),
        },
    }


def default_result_dirs():
    return {
        "baseline": result_dir_from_config(BASELINE_CONFIG),
        "meanstate": result_dir_from_config(MEANSTATE_CONFIG),
    }


def build_summary(baseline_dir, meanstate_dir):
    return {
        "baseline": summarize_case(baseline_dir),
        "meanstate": summarize_case(meanstate_dir),
    }


def main():
    defaults = default_result_dirs()
    parser = argparse.ArgumentParser(
        description="Compare redesigned OSSE baseline against the controlled mean-state variant."
    )
    parser.add_argument("--baseline-dir", default=str(defaults["baseline"]))
    parser.add_argument("--meanstate-dir", default=str(defaults["meanstate"]))
    parser.add_argument(
        "--output-json",
        default=str(Path(load_config(BASELINE_CONFIG)["output_dir"]) / "redesigned_osse_meanstate_comparison.json"),
    )
    args = parser.parse_args()

    summary = build_summary(Path(args.baseline_dir), Path(args.meanstate_dir))
    output = Path(args.output_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
