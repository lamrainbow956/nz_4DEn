"""Create an assimilation prior flux file from an OSSE truth flux file."""

from __future__ import annotations

import argparse
from pathlib import Path

import xarray as xr


def create_scaled_prior(true_flux_path: Path, output_path: Path, scale: float = 0.5) -> Path:
    """Write a prior flux dataset whose NEE is ``scale`` times the truth NEE."""
    if scale <= 0:
        raise ValueError("scale must be positive")

    with xr.open_dataset(true_flux_path) as ds:
        if "NEE" not in ds:
            raise ValueError(f"{true_flux_path} does not contain required variable 'NEE'")

        prior_ds = ds.copy(deep=True)
        prior_ds["NEE"] = prior_ds["NEE"] * scale
        prior_ds["NEE"].attrs.update(ds["NEE"].attrs)
        prior_ds.attrs.update(ds.attrs)
        prior_ds.attrs["source_role"] = "assimilation_prior"
        prior_ds.attrs["derived_from"] = str(true_flux_path)
        prior_ds.attrs["prior_scale"] = float(scale)
        prior_ds.attrs.pop("flux_scale", None)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        prior_ds.to_netcdf(output_path)

    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create a prior flux NetCDF file by scaling true-flux NEE."
    )
    parser.add_argument("--true-flux", required=True, type=Path, help="Input true flux NetCDF path.")
    parser.add_argument("--output", required=True, type=Path, help="Output prior flux NetCDF path.")
    parser.add_argument("--scale", type=float, default=0.5, help="Scale applied to NEE.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output_path = create_scaled_prior(args.true_flux, args.output, args.scale)
    print(f"Wrote scaled prior flux: {output_path}")


if __name__ == "__main__":
    main()
