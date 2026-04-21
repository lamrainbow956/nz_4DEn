"""
Regional plotting helpers.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import xarray as xr
import yaml

from .base import ensure_plot_dir, have_run_outputs, run_output_path


def _region_config_path(config):
    return os.path.join(config["input_dir"], "regions", "config_regions.yml")


def _load_region_names(config, n_regions=15):
    config_path = _region_config_path(config)
    if not os.path.exists(config_path):
        print(f"  Regional config missing; using default labels ({config_path})")
        return [f"Region_{i}" for i in range(1, n_regions + 1)]

    with open(config_path, "r", encoding="utf-8") as handle:
        region_config = yaml.safe_load(handle) or {}
    return region_config.get("region_name", list(range(1, n_regions + 1)))[:n_regions]


def _get_region_dim(dataset):
    for dim_name in ("reg", "grid"):
        if dim_name in dataset.dims:
            return dim_name
    return None


def plot_region_flux_monthly(config, output_path=None):
    """
    Plot monthly regional prior/posterior flux bars.
    """
    region_names = _load_region_names(config)

    prior = xr.open_dataset(run_output_path(config, "prior_flux_monthly_reg.nc"))
    prior_sd = xr.open_dataset(run_output_path(config, "prior_error_sd_monthly_reg.nc"))
    post = xr.open_dataset(run_output_path(config, "post_flux_monthly_reg.nc"))
    post_sd = xr.open_dataset(run_output_path(config, "post_error_sd_monthly_reg.nc"))

    region_dim = _get_region_dim(post)
    if region_dim is None or _get_region_dim(prior) is None:
        print("  Skipping regional monthly bars (regional monthly outputs not in reg/grid format)")
        prior.close()
        prior_sd.close()
        post.close()
        post_sd.close()
        return

    sns.set_theme(style="whitegrid")
    n_regions = min(15, post.sizes[region_dim])
    df = pd.DataFrame(
        {
            "region": region_names[:n_regions],
            "prior": prior["NEE"].data[:n_regions] * 1e6,
            "prior_unc": prior_sd["NEE_unc"].data[:n_regions] * 1e6,
            "posterior": post["NEE"].data[:n_regions] * 1e6,
            "posterior_unc": post_sd["NEE_unc"].data[:n_regions] * 1e6,
        }
    ).set_index("region")

    fig, ax = plt.subplots(figsize=(6, 4))
    df[["prior", "posterior"]].plot.bar(
        ax=ax,
        color=["r", "b"],
        yerr=df[["prior_unc", "posterior_unc"]].to_numpy().T,
        error_kw=dict(linewidth=0.5, capsize=2, elinewidth=0.5),
    )
    ax.axhline(y=0, color="k", linewidth=0.5, linestyle="--")
    ax.set_ylim(-20, 20)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=60, fontsize=5)
    ax.set_yticks(np.arange(-20, 20, 5))
    ax.set_xlabel("Region", fontsize=6)
    ax.set_ylabel(r"CO$_{2}$ Flux [$\mu$mol m$^{-2}$ s$^{-1}$]", fontsize=6)
    ax.legend(prop={"size": 6})

    if output_path is None:
        output_path = ensure_plot_dir(config, "00_common/regional/region_flux_monthly.png")
    else:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight", dpi=600)
    plt.close()

    prior.close()
    prior_sd.close()
    post.close()
    post_sd.close()


def plot_region_diurnal_cycle(config, output_path=None):
    """
    Plot diurnal cycles for the first 15 regions.
    """
    region_names = _load_region_names(config)

    prior = xr.open_dataset(run_output_path(config, "prior_flux_reg.nc"))
    post = xr.open_dataset(run_output_path(config, "post_flux_reg.nc"))

    prior_region_dim = _get_region_dim(prior)
    post_region_dim = _get_region_dim(post)
    if prior_region_dim is None or post_region_dim is None:
        print("  Skipping diurnal cycle plot (regional flux outputs not in reg/grid format)")
        prior.close()
        post.close()
        return

    if "hour" in prior:
        prior = prior.assign_coords(hour=(["time"], (prior["hour"].data + 12) % 24))
    elif "time" in prior.coords:
        prior = prior.assign_coords(hour=(["time"], xr.DataArray(prior["time"].dt.hour.data, dims=["time"])))
    else:
        print("  Skipping diurnal cycle plot (prior regional flux missing hour/time coordinate)")
        prior.close()
        post.close()
        return

    if "hour" in post:
        post = post.assign_coords(hour=(["time"], (post["hour"].data + 12) % 24))
    elif "time" in post.coords:
        post = post.assign_coords(hour=(["time"], xr.DataArray(post["time"].dt.hour.data, dims=["time"])))
    else:
        print("  Skipping diurnal cycle plot (posterior regional flux missing hour/time coordinate)")
        prior.close()
        post.close()
        return

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(nrows=3, ncols=5, figsize=(20, 12))
    axes = axes.flatten()

    n_regions = min(15, prior.sizes[prior_region_dim], post.sizes[post_region_dim], len(region_names))
    for i in range(n_regions):
        ax = axes[i]
        prior_df = (prior["NEE"] * 1e6).isel({prior_region_dim: i}).to_dataframe().reset_index()
        post_df = (post["NEE"] * 1e6).isel({post_region_dim: i}).to_dataframe().reset_index()

        ax.axhline(y=0, color="darkgray", linewidth=2)
        sns.lineplot(x="hour", y="NEE", data=prior_df, errorbar="sd", color="r", label="Prior", ax=ax)
        sns.lineplot(x="hour", y="NEE", data=post_df, errorbar="sd", color="b", label="Posterior", ax=ax)

        ax.set_xlabel("Hour of Day (NZST)")
        ax.set_ylabel(r"CO$_{2}$ Flux [$\mu$mol m$^{-2}$ s$^{-1}$]")
        ax.set_xlim(0, 21)
        ax.set_xticks([0, 3, 6, 9, 12, 15, 18, 21])
        ax.set_ylim(-100, 100)
        ax.set_title(region_names[i])

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(1.07, 1))

    if output_path is None:
        output_path = ensure_plot_dir(config, "00_common/regional/region_diurnal_cycle.png")
    else:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight", dpi=600)
    plt.close()

    prior.close()
    post.close()


def plot_all_regional(config):
    """
    Generate regional plots when source artifacts are available.
    """
    print("Generating regional plots...")

    if have_run_outputs(config, [
        "prior_flux_monthly_reg.nc",
        "prior_error_sd_monthly_reg.nc",
        "post_flux_monthly_reg.nc",
        "post_error_sd_monthly_reg.nc",
    ]):
        plot_region_flux_monthly(config)
    else:
        print("  Skipping regional monthly bars (regional uncertainty outputs unavailable)")

    if have_run_outputs(config, ["prior_flux_reg.nc", "post_flux_reg.nc"]):
        plot_region_diurnal_cycle(config)
    else:
        print("  Skipping regional diurnal cycle (regional flux outputs unavailable)")

    print("  Regional plots complete.")
