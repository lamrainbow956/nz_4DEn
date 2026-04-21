#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
# Construct ensemble for Ensemble Kalman Filter inversion.
#
# Generates prior ensemble from flux and uncertainty fields using EnKF methods.
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

# ---------------------------- Import Packages --------------------------------
# Import python packages
import numpy as np
import pandas as pd
import xarray as xr
import os

# Import custom modules
from util_funcs import save, grid_sum, get_valid_grid_indices
from enkf.ensemble import generate_prior_ensemble, generate_prior_ensemble_correlated
# -----------------------------------------------------------------------------


def process_prior_ensemble(config, grid, biopriorType=None, input_path=None,
                           n_members=100, use_correlated=False, corr_matrix=None,
                           seed=42):
    """
    Process prior flux and generate ensemble members.

    Args:
        config: Configuration dictionary
        grid: Grid dataset with spatial information
        biopriorType: Type of biosphere prior
        input_path: Optional path to prior flux files
        n_members: Number of ensemble members (default: 100)
        use_correlated: If True, use correlated ensemble generation
        corr_matrix: Correlation matrix for correlated ensemble
        seed: Random seed for reproducibility

    Returns:
        Ensemble dataset with shape (time, grid, member)
    """
    try:
        # Load prior flux and uncertainty
        if input_path is None:
            input_path = os.path.join(
                config['input_dir'],
                f"priors/priors/land/{biopriorType}",
                "prior_*.nc"
            )
        prior = xr.open_mfdataset(input_path).sel(
            time=slice(config['times'][0], config['times'][-1])
        ).load()

        # Extract flux and uncertainty as numpy arrays
        # Shape: (time, grid)
        prior_flux = prior['NEE'].data
        prior_unc = prior['NEE_unc'].data

        # Generate ensemble
        # Shape output: (n_state, n_members) where n_state = time * grid
        n_state = prior_flux.size

        if use_correlated and corr_matrix is not None:
            # Flatten for correlated generation
            prior_flux_flat = prior_flux.flatten()
            prior_unc_flat = prior_unc.flatten()

            ensemble_flat = generate_prior_ensemble_correlated(
                prior_flux_flat.reshape(1, -1),
                prior_unc_flat.reshape(1, -1),
                corr_matrix,
                n_members,
                seed=seed
            )
            # Reshape to (time*grid, n_members)
            ensemble_flat = ensemble_flat.reshape(-1, n_members)
        else:
            # Independent ensemble generation
            ensemble_flat = generate_prior_ensemble(
                prior_flux.flatten().reshape(-1, 1),
                prior_unc.flatten().reshape(-1, 1),
                n_members,
                seed=seed
            )

        # Reshape ensemble to (time, grid, member)
        n_time = len(prior['time'])
        n_grid = len(prior['grid'])
        ensemble_3d = ensemble_flat.reshape(n_time, n_grid, n_members)

        # Create xarray dataset
        ensemble = xr.Dataset(
            data_vars=dict(
                NEE_ensemble=(['time', 'grid', 'member'], ensemble_3d)
            ),
            coords=dict(
                time=(['time'], pd.to_datetime(prior['time'].data)),
                grid=(['grid'], prior['grid'].data),
                member=(['member'], np.arange(1, n_members + 1))
            )
        )

        # Also save ensemble mean and spread for diagnostics
        ensemble_mean = np.mean(ensemble_3d, axis=2)
        ensemble_spread = np.std(ensemble_3d, axis=2, ddof=1)

        ensemble = ensemble.assign(
            NEE_mean=(['time', 'grid'], ensemble_mean),
            NEE_spread=(['time', 'grid'], ensemble_spread)
        )

        return ensemble

    except Exception as e:
        print(f"Error processing prior ensemble: {e}")
        raise


def process_prior_ensemble_from_saved(config, n_members=100, seed=42, args=None):
    """
    Generate ensemble from saved prior_flux.nc file.

    This function reads the prior flux and uncertainty from the saved
    prior_flux.nc file (created by construct_flux_vec.py) and generates
    an ensemble for EnKF inversion.

    Args:
        config: Configuration dictionary
        n_members: Number of ensemble members (default: 100)
        seed: Random seed for reproducibility
        args: Command-line arguments (optional, may contain flux scaling)

    Returns:
        Ensemble xarray.Dataset
    """
    try:
        # Load saved prior flux
        prior_path = os.path.join(config['output_dir'],
                                  f"{config['name']}/prior_flux.nc")
        prior = xr.open_dataset(prior_path).load()

        # Extract flux and uncertainty
        # Shape: (time, grid)
        prior_flux = prior['NEE'].data
        prior_unc = prior['NEE_unc'].data

        # Apply flux uncertainty scaling if provided
        flux_scale = 1.0
        if args is not None and hasattr(args, 'flux') and args.flux is not None:
            flux_scale = args.flux
            print(f"...applying flux uncertainty scaling: {flux_scale}")

        # Scale the uncertainty (flux mean is not scaled, only the uncertainty)
        prior_unc_scaled = prior_unc * flux_scale

        # Flatten to 1D state vector for ensemble generation
        n_state = prior_flux.size
        prior_flux_flat = prior_flux.flatten()
        prior_unc_flat = prior_unc_scaled.flatten()

        # Print diagnostics with scaling info
        print(f"...generating ensemble with {n_members} members...")
        print(f"    State vector size: {n_state}")
        print(f"    Prior flux range: [{prior_flux_flat.min():.3e}, {prior_flux_flat.max():.3e}]")
        print(f"    Prior unc range (scaled): [{prior_unc_flat.min():.3e}, {prior_unc_flat.max():.3e}]")
        if flux_scale != 1.0:
            print(f"    (Original unc range: [{prior_unc.flatten().min():.3e}, {prior_unc.flatten().max():.3e}])")

        # Generate independent ensemble
        ensemble_flat = generate_prior_ensemble(
            prior_flux_flat.reshape(-1, 1),
            prior_unc_flat.reshape(-1, 1),
            n_members,
            seed=seed
        )

        # Get dimensions
        n_time = len(prior['time'])
        n_grid = len(prior['grid'])

        # Reshape to (time, grid, member)
        ensemble_3d = ensemble_flat.reshape(n_time, n_grid, n_members)

        # Create xarray dataset
        ensemble = xr.Dataset(
            data_vars=dict(
                NEE_ensemble=(['time', 'grid', 'member'], ensemble_3d)
            ),
            coords=dict(
                time=(['time'], prior['time'].data),
                year=(['time'], prior['year'].data),
                t=(['time'], prior['t'].data),
                hour=(['time'], prior['hour'].data),
                grid=(['grid'], prior['grid'].data),
                member=(['member'], np.arange(1, n_members + 1))
            )
        )

        # Add ensemble statistics
        ensemble_mean = np.mean(ensemble_3d, axis=2)
        ensemble_spread = np.std(ensemble_3d, axis=2, ddof=1)

        ensemble = ensemble.assign(
            NEE_mean=(['time', 'grid'], ensemble_mean),
            NEE_spread=(['time', 'grid'], ensemble_spread)
        )

        # Diagnostics
        print(f"    Ensemble mean range: [{ensemble_mean.min():.3e}, {ensemble_mean.max():.3e}]")
        print(f"    Ensemble spread range: [{ensemble_spread.min():.3e}, {ensemble_spread.max():.3e}]")

        return ensemble

    except Exception as e:
        print(f"Error processing prior ensemble from saved: {e}")
        raise


def construct_ensemble(year, month, config, args=None):
    """
    Construct prior ensemble for EnKF inversion.

    This function generates an ensemble of prior flux realizations
    from the prior flux and uncertainty fields. The ensemble is used
    by the EnKF to represent the prior error covariance matrix.

    Args:
        year: Year for inversion
        month: Month for inversion
        config: Configuration dictionary
        args: Command-line arguments (optional, may contain n_members, seed)
    """
    print('...constructing prior ensemble for EnKF...')

    # Get ensemble parameters from config or args
    n_members = config.get('n_members', 100)
    seed = config.get('ensemble_seed', 42)
    use_correlated = config.get('use_correlated_ensemble', False)

    # Override with command-line arguments if provided
    if args is not None:
        if hasattr(args, 'n_members') and args.n_members is not None:
            n_members = args.n_members
        if hasattr(args, 'seed') and args.seed is not None:
            seed = args.seed

    print(f"    Configuration:")
    print(f"      n_members: {n_members}")
    print(f"      seed: {seed}")
    print(f"      use_correlated: {use_correlated}")

    # Load grid
    grid = xr.open_dataset(os.path.join(config['input_dir'], "grid/grid.nc"))

    # Generate ensemble from saved prior_flux.nc
    # (assumes construct_flux_vec.py has already been run)
    ensemble = process_prior_ensemble_from_saved(config, n_members, seed, args)

    # Save ensemble
    save(ensemble, 'prior_ensemble', config)
    print(f"...prior ensemble saved to {config['output_dir']}{config['name']}/prior_ensemble.nc")

    # For OSSE, also save 'true' ensemble (single member = truth)
    if config.get('biosynthType', 'None') != 'None':
        print('...saving true flux for OSSE...')
        true_flux_path = os.path.join(config['output_dir'],
                                      f"{config['name']}/true_flux.nc")
        if os.path.exists(true_flux_path):
            true_flux = xr.open_dataset(true_flux_path).load()
            # Expand to ensemble format for consistency
            true_ensemble = true_flux.expand_dims('member', axis=-1)
            true_ensemble = true_ensemble.assign_coords(member=[0])
            true_ensemble = true_ensemble.rename({'NEE': 'NEE_ensemble'})
            save(true_ensemble, 'true_ensemble', config)
            print(f"...true ensemble saved")


def verify_ensemble(ensemble, prior_flux, n_members_expected=100):
    """
    Verify ensemble properties.

    Args:
        ensemble: Ensemble dataset
        prior_flux: Prior flux dataset
        n_members_expected: Expected number of ensemble members

    Returns:
        bool: True if ensemble passes verification
    """
    n_members = len(ensemble['member'])

    # Check member count
    if n_members != n_members_expected:
        print(f"Warning: Expected {n_members_expected} members, got {n_members}")
        return False

    # Check ensemble mean matches prior
    ensemble_mean = ensemble['NEE_mean'].data
    prior_mean = prior_flux['NEE'].data

    if not np.allclose(ensemble_mean, prior_mean, rtol=0.01):
        max_diff = np.max(np.abs(ensemble_mean - prior_mean))
        print(f"Warning: Ensemble mean differs from prior by max {max_diff:.3e}")
        return False

    # Check spread is positive
    if np.any(ensemble['NEE_spread'].data < 0):
        print("Warning: Negative ensemble spread detected")
        return False

    print("Ensemble verification passed")
    return True


def build_cycle_prior_ensemble(cycle_hours, prev_posterior, prev_cycle_hours, config, args=None):
    """
    Build prior ensemble for a specific cycling EnSRF cycle.

    - Cycle 1: 100% SiB4 prior
    - Cycle n>1: overlap region uses previous cycle posterior,
                 new region uses SiB4 prior

    Args:
        cycle_hours: List of hour indices for this cycle (1-based)
        prev_posterior: Previous cycle posterior ensemble (None for Cycle 1)
        prev_cycle_hours: Previous cycle hour range (None for Cycle 1)
        config: Configuration dictionary
        args: Command-line arguments (optional)

    Returns:
        prior_ensemble: xarray Dataset with NEE_ensemble (time, grid, member)
    """
    from enkf.cycling_enkf import build_cycle_prior

    # Delegate to cycling_enkf.py implementation
    return build_cycle_prior(cycle_hours, prev_cycle_hours, prev_posterior, config)


# -----------------------------------------------------------------------------
