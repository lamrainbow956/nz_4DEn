"""
Common timeseries plotting helpers.
"""

import os

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import seaborn as sns
import xarray as xr

from .base import ensure_plot_dir, have_run_outputs, run_output_path


def plot_nz_timeseries(config, output_path=None):
    """
    Plot daily NZ prior and posterior flux with uncertainty bands.
    """
    prior = xr.open_dataset(run_output_path(config, "prior_flux_daily_nz.nc"))
    prior_sd = xr.open_dataset(run_output_path(config, "prior_error_sd_daily_nz.nc")).isel(nz=0)
    post = xr.open_dataset(run_output_path(config, "post_flux_daily_nz.nc"))
    post_sd = xr.open_dataset(run_output_path(config, "post_error_sd_daily_nz.nc")).isel(nz=0)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(prior["t"].data, prior["NEE"].data * 1e6, "r")
    ax.fill_between(
        prior["t"].data,
        (prior["NEE"].data - prior_sd["NEE_unc"].data) * 1e6,
        (prior["NEE"].data + prior_sd["NEE_unc"].data) * 1e6,
        color="r",
        alpha=0.2,
    )
    ax.plot(post["t"].data, post["NEE"].data * 1e6, "b")
    ax.fill_between(
        post["t"].data,
        (post["NEE"].data - post_sd["NEE_unc"].data) * 1e6,
        (post["NEE"].data + post_sd["NEE_unc"].data) * 1e6,
        color="b",
        alpha=0.2,
    )

    ax.axhline(y=0, color="k", linewidth=0.5, linestyle="--", zorder=0)
    locator = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.set_xlabel("Time")
    ax.set_ylabel(r"CO$_{2}$ Flux [$\mu$mol m$^{-2}$ s$^{-1}$]")
    ax.set_ylim(-5, 5)
    ax.set_title("NZ Flux Timeseries", fontsize=9)

    if output_path is None:
        output_path = ensure_plot_dir(config, "00_common/timeseries/nz_timeseries.png")
    else:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

    plt.savefig(output_path, bbox_inches="tight", dpi=600)
    plt.close()

    prior.close()
    prior_sd.close()
    post.close()
    post_sd.close()


def plot_nz_uncertainty_timeseries(config, output_path=None):
    """
    Plot daily NZ prior and posterior uncertainty.
    """
    prior_sd = xr.open_dataset(run_output_path(config, "prior_error_sd_daily_nz.nc")).isel(nz=0)
    post_sd = xr.open_dataset(run_output_path(config, "post_error_sd_daily_nz.nc")).isel(nz=0)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(prior_sd["t"].data, prior_sd["NEE_unc"].data * 1e6, "r", label="Prior")
    ax.fill_between(prior_sd["t"].data, 0, prior_sd["NEE_unc"].data * 1e6, color="r", alpha=0.2)
    ax.plot(post_sd["t"].data, post_sd["NEE_unc"].data * 1e6, "b", label="Posterior")
    ax.fill_between(post_sd["t"].data, 0, post_sd["NEE_unc"].data * 1e6, color="b", alpha=0.2)

    locator = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.set_xlabel("Time")
    ax.set_ylabel(r"CO$_{2}$ Flux Uncertainty [$\mu$mol m$^{-2}$ s$^{-1}$]")
    ax.set_title("NZ Uncertainty", fontsize=9)
    ax.legend(prop={"size": 6})

    if output_path is None:
        output_path = ensure_plot_dir(config, "00_common/timeseries/nz_uncertainty_timeseries.png")
    else:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight", dpi=600)
    plt.close()

    prior_sd.close()
    post_sd.close()


def plot_observation_timeseries(config, output_path=None):
    """
    Plot station observation/prior/posterior timeseries.
    """
    observations = xr.open_dataset(run_output_path(config, "observations.nc"))
    prior_obs = xr.open_dataset(run_output_path(config, "prior_observations.nc"))
    post_obs = xr.open_dataset(run_output_path(config, "post_observations.nc"))

    combined_plots = []
    for station in observations["station"].data:
        plt.figure(figsize=(12, 4))

        station_dir = os.path.join(config["output_dir"], config["name"], "plots", "00_common", "observations")
        os.makedirs(station_dir, exist_ok=True)

        station_data = prior_obs["dat_X"].sel(station=station).to_dataframe().reset_index()
        sns.lineplot(x="obs_time", y="dat_X", data=station_data, color="r", linewidth=1, label="Prior")
        station_data = post_obs["dat_X"].sel(station=station).to_dataframe().reset_index()
        sns.lineplot(x="obs_time", y="dat_X", data=station_data, color="b", linewidth=1, label="Posterior")
        station_data = observations["dat_X"].sel(station=station).to_dataframe().reset_index()
        sns.lineplot(
            x="obs_time",
            y="dat_X",
            data=station_data,
            linestyle="",
            marker="o",
            color="k",
            markersize=3,
            label="Observations",
        )

        plt.axhline(y=0, color="darkgray", linewidth=2)
        plt.xlabel("Time")
        plt.ylabel(r"CO$_{2}$ (ppm)")
        plt.ylim(-25, 50)
        plt.legend(loc="upper right")
        plt.title(f"{station}")
        plt.tight_layout()

        station_path = os.path.join(station_dir, f"observation_timeseries_{station}.png")
        plt.savefig(station_path, bbox_inches="tight", dpi=600)
        combined_plots.append(station_path)
        plt.close()

    from PIL import Image

    images = [Image.open(path) for path in combined_plots]
    width, height = images[0].size
    combined = Image.new("RGB", (width, height * len(images)))
    for i, img in enumerate(images):
        combined.paste(img, (0, i * height))

    combined_dir = os.path.join(config["output_dir"], config["name"], "plots", "00_common", "observations")
    os.makedirs(combined_dir, exist_ok=True)
    combined_output = output_path if output_path else os.path.join(combined_dir, "observation_timeseries.png")
    combined.save(combined_output)

    observations.close()
    prior_obs.close()
    post_obs.close()


def plot_all_timeseries(config):
    """
    Generate common timeseries plots when inputs are available.
    """
    print("Generating timeseries plots...")

    nz_files = [
        "prior_flux_daily_nz.nc",
        "prior_error_sd_daily_nz.nc",
        "post_flux_daily_nz.nc",
        "post_error_sd_daily_nz.nc",
    ]
    if have_run_outputs(config, nz_files):
        plot_nz_timeseries(config)
        plot_nz_uncertainty_timeseries(config)
    else:
        print("  Skipping NZ timeseries (NZ flux or uncertainty outputs unavailable)")

    if have_run_outputs(config, [
        "observations.nc",
        "prior_observations.nc",
        "post_observations.nc",
    ]):
        plot_observation_timeseries(config)
    else:
        print("  Skipping observation timeseries (observation fit outputs unavailable)")

    print("  Timeseries plots complete.")
