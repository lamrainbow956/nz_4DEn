"""
Common diagnostic plotting helpers.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from .base import ensure_plot_dir, have_run_outputs, run_output_path


def plot_observation_residuals(config, output_path=None):
    """
    Plot prior and posterior observation residuals by station.
    """
    observations = xr.open_dataset(run_output_path(config, "observations.nc"))
    prior_obs = xr.open_dataset(run_output_path(config, "prior_observations.nc"))
    post_obs = xr.open_dataset(run_output_path(config, "post_observations.nc"))

    n_stations = len(observations["station"].data)
    fig, axs = plt.subplots(nrows=n_stations, ncols=2, figsize=(16, 4 * n_stations))
    if n_stations == 1:
        axs = axs.reshape(1, -1)

    plt.subplots_adjust(wspace=0)

    for i, station in enumerate(observations["station"].data):
        obs = observations["dat_X"].sel(station=station).data
        prior = prior_obs["dat_X"].sel(station=station).data
        post = post_obs["dat_X"].sel(station=station).data
        time = observations["obs_time"].data

        res_prior = prior - obs
        res_post = post - obs

        axs[i, 0].axhline(y=0, color="k", linestyle="--", linewidth=0.5)
        axs[i, 0].plot(time, res_prior, ".", color="r", label="Prior", markersize=3)
        axs[i, 0].plot(time, res_post, ".", color="b", label="Posterior", markersize=3)
        axs[i, 0].set_title(f"{station}")
        axs[i, 0].set_ylim(-10, 10)
        axs[i, 0].set_xlabel("Time")
        axs[i, 0].set_ylabel("Residual (ppm)")
        axs[i, 0].legend()

        bins = np.linspace(-10, 10, 40)
        axs[i, 1].hist(
            res_prior[~np.isnan(res_prior)],
            bins=bins,
            color="r",
            alpha=0.5,
            label="Prior",
            orientation="horizontal",
        )
        axs[i, 1].hist(
            res_post[~np.isnan(res_post)],
            bins=bins,
            color="b",
            alpha=0.5,
            label="Posterior",
            orientation="horizontal",
        )
        axs[i, 1].axhline(
            y=np.nanmean(res_prior),
            color="r",
            linestyle="--",
            label=f"Prior bias: {np.nanmean(res_prior):.2f}",
        )
        axs[i, 1].axhline(
            y=np.nanmean(res_post),
            color="b",
            linestyle="--",
            label=f"Post bias: {np.nanmean(res_post):.2f}",
        )
        axs[i, 1].set_ylim(-10, 10)
        axs[i, 1].legend()

    if output_path is None:
        output_path = ensure_plot_dir(config, "00_common/diagnostics/observation_residuals.png")
    else:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

    plt.savefig(output_path, dpi=800, bbox_inches="tight")
    plt.close()

    observations.close()
    prior_obs.close()
    post_obs.close()


def plot_all_diagnostics_common(config):
    """
    Generate common diagnostics when inputs are available.
    """
    print("Generating common diagnostics...")
    if have_run_outputs(config, [
        "observations.nc",
        "prior_observations.nc",
        "post_observations.nc",
    ]):
        plot_observation_residuals(config)
    else:
        print("  Skipping common diagnostics (observation fit outputs unavailable)")
    print("  Common diagnostics complete.")
