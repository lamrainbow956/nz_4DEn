"""
Common timeseries plotting helpers.
"""

import os

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import xarray as xr

from .base import ensure_plot_dir, have_run_outputs, run_output_path


def _observation_series_var(*datasets):
    """
    Prefer concentration if all datasets provide it, otherwise fall back to mole fraction.
    """
    if all("dat_C" in ds.data_vars for ds in datasets):
        return "dat_C", r"CO$_{2}$ Concentration [g m$^{-3}$]"
    return "dat_X", r"CO$_{2}$ (ppm)"


def _apply_dynamic_ylim(ax, *arrays):
    """
    Set readable y-limits from the finite data range, with a small margin.
    """
    finite = []
    for arr in arrays:
        arr = np.asarray(arr)
        vals = arr[np.isfinite(arr)]
        if vals.size:
            finite.append(vals)
    if not finite:
        return

    values = np.concatenate(finite)
    vmin = float(values.min())
    vmax = float(values.max())
    if np.isclose(vmin, vmax):
        pad = max(abs(vmin) * 0.1, 1e-6)
    else:
        pad = max((vmax - vmin) * 0.1, 1e-6)
    ax.set_ylim(vmin - pad, vmax + pad)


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

        _apply_dynamic_ylim(
            plt.gca(),
            prior_obs["dat_X"].sel(station=station).data,
            post_obs["dat_X"].sel(station=station).data,
            observations["dat_X"].sel(station=station).data,
        )

        plt.axhline(y=0, color="darkgray", linewidth=2)
        plt.xlabel("Time")
        plt.ylabel(r"CO$_{2}$ (ppm)")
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


def plot_true_prior_post_concentration_timeseries(config, output_path=None):
    """
    Plot a multi-panel station timeseries for true, prior, and posterior simulations.
    """
    true_obs = xr.open_dataset(run_output_path(config, "true_observations.nc"))
    prior_obs = xr.open_dataset(run_output_path(config, "prior_observations.nc"))
    post_obs = xr.open_dataset(run_output_path(config, "post_observations.nc"))

    stations = list(true_obs["station"].data)
    fig, axes = plt.subplots(len(stations), 1, figsize=(14, 4 * len(stations)), sharex=True)
    if len(stations) == 1:
        axes = [axes]

    var_name, ylabel = _observation_series_var(true_obs, prior_obs, post_obs)

    for ax, station in zip(axes, stations):
        time = true_obs["obs_time"].data
        true_values = true_obs[var_name].sel(station=station).data
        prior_values = prior_obs[var_name].sel(station=station).data
        post_values = post_obs[var_name].sel(station=station).data
        ax.plot(time, true_values, color="k", linewidth=1.2, label="True")
        ax.plot(time, prior_values, color="r", linewidth=1.0, label="Prior")
        ax.plot(time, post_values, color="b", linewidth=1.0, label="Posterior")
        ax.axhline(y=0, color="darkgray", linewidth=0.8, linestyle="--")
        ax.set_ylabel(ylabel)
        ax.set_title(str(station))
        ax.legend(loc="upper right", fontsize=7)
        _apply_dynamic_ylim(ax, true_values, prior_values, post_values)

    locator = mdates.AutoDateLocator()
    axes[-1].xaxis.set_major_locator(locator)
    axes[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    axes[-1].set_xlabel("Time")
    plt.tight_layout()

    if output_path is None:
        output_path = ensure_plot_dir(config, "00_common/timeseries/concentration_true_prior_post_timeseries.png")
    else:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

    plt.savefig(output_path, bbox_inches="tight", dpi=600)
    plt.close()

    true_obs.close()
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

    if have_run_outputs(config, [
        "true_observations.nc",
        "prior_observations.nc",
        "post_observations.nc",
    ]):
        plot_true_prior_post_concentration_timeseries(config)
    else:
        print("  Skipping true/prior/post concentration timeseries (simulation outputs unavailable)")

    print("  Timeseries plots complete.")
