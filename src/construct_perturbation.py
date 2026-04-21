import numpy as np
import xarray as xr
import os

def construct_prior_error_cov_with_flux_adjustment(year, month, config, flux_true_path, 
                                                  spatial_std=1.0, temporal_std=1.0):
    """
    Construct prior flux using precomputed spatial and temporal correlation matrices.
    Uses efficient Kronecker sampling to avoid constructing full covariance matrix.
    """
    print('...loading precomputed prior error correlation matrices...')
    
    # Load grid to extract unique grid indices (needed for mapping perturbation back)
    grid = xr.open_dataset(config['input_dir'] + "grid/grid.nc")
    unique_indices = np.unique(grid['grididx'].data[~np.isnan(grid['grididx'].data)])
    unique_indices = np.array(sorted([int(x) for x in unique_indices]))
    print(f"Number of unique grid indices: {len(unique_indices)}")

    # Load true flux
    flux_true = xr.open_dataset(flux_true_path)
    
    # Determine flux variable name
    flux_var_names = [v for v in flux_true.data_vars if 'flux' in v.lower() or 'co2' in v.lower() or 'carbon' in v.lower()]
    if not flux_var_names:
        flux_var_names = [list(flux_true.data_vars)[0]]
    flux_var_name = flux_var_names[0]
    print(f"Detected flux variable name: {flux_var_name}")
    
    true_flux_values = flux_true[flux_var_name].values
    true_flux_mean = np.nanmean(true_flux_values)
    true_flux_std = np.nanstd(true_flux_values)
    print(f"True flux statistics - Mean: {true_flux_mean:.6f}, Std: {true_flux_std:.6f}")
    
    # Generate base prior as true flux + small random noise
    base_perturbation_std = min(0.1, true_flux_std * 0.1)
    small_perturbation = np.random.normal(0, base_perturbation_std, size=true_flux_values.shape)
    prior_flux_values = true_flux_values + small_perturbation
    
    prior_flux_ds = xr.Dataset({
        'NEE': (flux_true[flux_var_name].dims, prior_flux_values)
    })
    for coord_name in flux_true.coords:
        prior_flux_ds = prior_flux_ds.assign_coords({coord_name: flux_true.coords[coord_name]})
    
    # >>>>>>>>>> LOAD PRECOMPUTED CORRELATION MATRICES <<<<<<<<<<
    spatial_corr_path = config.get('spatial_corr_file')
    temporal_corr_path = config.get('temporal_corr_file')
    
    if not os.path.exists(spatial_corr_path):
        raise FileNotFoundError(f"Spatial correlation file not found: {spatial_corr_path}")
    if not os.path.exists(temporal_corr_path):
        raise FileNotFoundError(f"Temporal correlation file not found: {temporal_corr_path}")
    
    print(f"Loading spatial correlation from: {spatial_corr_path}")
    print(f"Loading temporal correlation from: {temporal_corr_path}")
    
    ds_spatial = xr.open_dataset(spatial_corr_path)
    ds_temporal = xr.open_dataset(temporal_corr_path)
    
    spatial_corr = ds_spatial['E'].values  # Shape: [N_unique, N_unique]
    temporal_corr = ds_temporal['D'].values  # Shape: [N_t, N_t]
    
    print(f'Loaded spatial corr shape: {spatial_corr.shape}')
    print(f'Loaded temporal corr shape: {temporal_corr.shape}')
    
    # Diagnostic: check diagonals
    spatial_diag = np.diag(spatial_corr)
    temporal_diag = np.diag(temporal_corr)
    print(f"Spatial diagonal: min={spatial_diag.min():.6f}, max={spatial_diag.max():.6f}, mean={spatial_diag.mean():.6f}")
    print(f"Temporal diagonal: min={temporal_diag.min():.6f}, max={temporal_diag.max():.6f}, mean={temporal_diag.mean():.6f}")
    
    # Basic consistency check
    if spatial_corr.shape[0] != spatial_corr.shape[1]:
        raise ValueError("Spatial correlation matrix must be square.")
    if temporal_corr.shape[0] != temporal_corr.shape[1]:
        raise ValueError("Temporal correlation matrix must be square.")
    
    n_spatial = spatial_corr.shape[0]
    n_temporal = temporal_corr.shape[0]
    
    # Memory estimation for logging only
    n_total = n_spatial * n_temporal
    full_cov_gb = (n_total ** 2 * 8) / (1024**3)
    vector_gb = (n_total * 8) / (1024**3)
    print(f"  -> Full cov matrix would require: {full_cov_gb:.2f} GB (avoided)")
    print(f"  -> Perturbation vector size: {vector_gb:.2f} GB (feasible)")

    # ALWAYS use efficient Kronecker sampling — it's safer and faster
    print("Using efficient Kronecker sampling (memory-safe)...")
    
    # DEBUG: Print received std parameters
    print(f"FUNCTION RECEIVED: spatial_std={spatial_std:.2e}, temporal_std={temporal_std:.2e}")
    
    # Ensure correlation matrices are positive semi-definite
    # Add tiny jitter for numerical stability
    jitter_s = 1e-10
    jitter_t = 1e-10
    
    try:
        L_s = np.linalg.cholesky(spatial_corr + jitter_s * np.eye(n_spatial))
    except np.linalg.LinAlgError:
        print("Spatial Cholesky failed; using eigendecomposition with clipping.")
        w_s, v_s = np.linalg.eigh(spatial_corr)
        w_s = np.clip(w_s, 0, None)
        L_s = v_s @ np.diag(np.sqrt(w_s))
    
    try:
        L_t = np.linalg.cholesky(temporal_corr + jitter_t * np.eye(n_temporal))
    except np.linalg.LinAlgError:
        print("Temporal Cholesky failed; using eigendecomposition with clipping.")
        w_t, v_t = np.linalg.eigh(temporal_corr)
        w_t = np.clip(w_t, 0, None)
        L_t = v_t @ np.diag(np.sqrt(w_t))
    
    # Scale by std AFTER cholesky decomposition
    L_s = L_s * spatial_std
    L_t = L_t * temporal_std

    # DEBUG: Check matrix norms before sampling
    print(f"  -> Spatial L norm: {np.linalg.norm(L_s):.4f}")
    print(f"  -> Temporal L norm: {np.linalg.norm(L_t):.4f}")

    # Generate random matrix Z: shape [n_spatial, n_temporal]
    Z = np.random.randn(n_spatial, n_temporal)
    print(f"  -> Z matrix stats: mean={Z.mean():.4f}, std={Z.std():.4f}")
    
    # Sample: X = L_s @ Z @ L_t.T  --> has cov = (L_s L_s^T) ⊗ (L_t L_t^T)
    perturb_matrix = L_s @ Z @ L_t.T  # Shape: [n_spatial, n_temporal]
    
    print(f"Generated perturbation matrix shape: {perturb_matrix.shape}")
    print(f"  -> Raw perturbation stats: min={perturb_matrix.min():.6f}, max={perturb_matrix.max():.6f}, std={perturb_matrix.std():.6f}")
    
    # SAFETY: Ensure perturbation has correct scale (in case of numerical issues)
    target_perturb_std = spatial_std * temporal_std
    current_perturb_std = np.std(perturb_matrix)
    if current_perturb_std > 0 and not np.isclose(current_perturb_std, target_perturb_std, rtol=0.1):
        scale_factor = target_perturb_std / current_perturb_std
        print(f"Rescaling perturbation by {scale_factor:.6e} to match target std {target_perturb_std:.6e}")
        perturb_matrix *= scale_factor
        print(f"  -> Scaled perturbation stats: min={perturb_matrix.min():.6f}, max={perturb_matrix.max():.6f}, std={perturb_matrix.std():.6f}")
    
    # Now map back to original grid
    if 'lat' in prior_flux_ds.dims and 'lon' in prior_flux_ds.dims:
        n_lat = len(prior_flux_ds['lat'])
        n_lon = len(prior_flux_ds['lon'])
        n_time = len(prior_flux_ds['time'])
        grididx_data = grid['grididx'].values  # 2D [lat, lon]
        
        n_s_used = min(n_spatial, len(unique_indices))
        n_t_used = min(n_temporal, n_time)
        
        # Truncate if needed
        perturb_trunc = perturb_matrix[:n_s_used, :n_t_used]
        
        final_perturb = np.zeros((n_time, n_lat, n_lon))
        for idx, grid_id in enumerate(unique_indices[:n_s_used]):
            mask = grididx_data == grid_id
            if np.any(mask):
                for t in range(n_t_used):
                    final_perturb[t, mask] = perturb_trunc[idx, t]
        
        final_flux_values = prior_flux_ds['NEE'].values + final_perturb
    else:
        # Fallback: flatten and reshape (rarely used)
        try:
            perturb_flat = perturb_matrix[:prior_flux_ds['NEE'].size].flatten()
            final_flux_values = prior_flux_ds['NEE'].values + perturb_flat.reshape(prior_flux_ds['NEE'].shape)
        except Exception as e:
            print(f"Fallback reshape failed: {e}. Using base perturbation.")
            final_flux_values = prior_flux_ds['NEE'].values + small_perturbation
    
    # Create final dataset with original coordinates
    final_dataset = xr.Dataset({
        'NEE': (prior_flux_ds['NEE'].dims, final_flux_values)
    })
    for coord_name in prior_flux_ds.coords:
        final_dataset = final_dataset.assign_coords({coord_name: prior_flux_ds.coords[coord_name]})
    
    print('...prior flux generation completed...')
    print(f'Final flux prior shape: {final_dataset["NEE"].shape}')
    return final_dataset


def main():
    """Main execution function"""
    print("="*70)
    print("FLUX PERTURBATION USING PRECOMPUTED CORRELATION MATRICES (EFFICIENT)")
    print("="*70)
    
    # Define paths
    grid_path = "/home/input/grid/grid.nc"
    flux_true_path = "/home/input/priors/priors/land/Biome_CenW/prior_2023_sib4_4_adjusted.nc"
    
    required_files = [grid_path, flux_true_path]
    missing_files = [f for f in required_files if not os.path.exists(f)]
    if missing_files:
        print(f"ERROR: Missing required files: {missing_files}")
        return 1

    # Configuration — now includes paths to precomputed correlation matrices
    config = {
        'spatial_corr_len': 100,
        'temporal_corr_len': 3,
        'sub_daily_corr_len': None,
        'decay_func': 'exponential',
        'scale_by_eco_similarity': False,
        'input_dir': "/home/input/",
        'output_dir': "/home/input/",
        'name': 'CARBON-NZ',
        'max_time_points': 20,
        # Precomputed correlation matrix paths
        'spatial_corr_file': "/home/CARBON-NZ/results_test/cara_2023_08/prior_error_corr_spatial.nc",
        'temporal_corr_file': "/home/CARBON-NZ/results_test/cara_2023_08/prior_error_corr_temporal.nc",
    }
    
    print("\nConfiguration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    
    # Load true flux to get its standard deviation for scaling
    try:
        flux_true_temp = xr.open_dataset(flux_true_path)
        flux_var_names = [v for v in flux_true_temp.data_vars if 'flux' in v.lower() or 'co2' in v.lower() or 'carbon' in v.lower()]
        if not flux_var_names:
            flux_var_names = [list(flux_true_temp.data_vars)[0]]
        flux_var_name = flux_var_names[0]
        true_flux_std = float(np.nanstd(flux_true_temp[flux_var_name].values))
        flux_true_temp.close()
        
        print(f"\nTrue flux std: {true_flux_std:.2e}")
        
        # Set reasonable perturbation scale: e.g., 20% of true flux std
        perturb_scale = true_flux_std * 0.2
        print(f"Using perturbation scale (spatial_std): {perturb_scale:.2e}")
        print(f"Temporal std: 1.0 (preserves correlation structure only)")
        
    except Exception as e:
        print(f"Warning: Could not compute true flux std: {e}. Using default scale.")
        perturb_scale = 1e-6  # fallback
    
    try:
        flux_prior = construct_prior_error_cov_with_flux_adjustment(
            year=2023, 
            month=6, 
            config=config, 
            flux_true_path=flux_true_path,
            spatial_std=perturb_scale,   # Controls overall perturbation magnitude
            temporal_std=1.0             # Only applies temporal correlation structure
        )
        
        print("\nResults Summary:")
        print(f"- Flux prior shape: {flux_prior['NEE'].shape}")
        print(f"- Flux prior coordinates: {flux_prior['NEE'].dims}")
        print(f"- Time steps: {len(flux_prior['time']) if 'time' in flux_prior.coords else 'N/A'}")
        print(f"- Lat points: {len(flux_prior['lat']) if 'lat' in flux_prior.coords else 'N/A'}")
        print(f"- Lon points: {len(flux_prior['lon']) if 'lon' in flux_prior.coords else 'N/A'}")
        
        flux_data = flux_prior['NEE']
        print(f"\nFlux Statistics:")
        print(f"- Min value: {flux_data.min().item():.6f}")
        print(f"- Max value: {flux_data.max().item():.6f}")
        print(f"- Mean value: {flux_data.mean().item():.6f}")
        print(f"- Std value: {flux_data.std().item():.6f}")
        
        # Save results
        output_dir = config['output_dir']
        os.makedirs(output_dir, exist_ok=True)
        output_file = f"{output_dir}flux_prior_{config['name']}_optimized.nc"
        flux_prior.to_netcdf(output_file)
        print(f"\nResults saved to: {output_file}")
        
        print("\nProcess completed successfully!")
        return 0
        
    except Exception as e:
        print(f"\nAn error occurred: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit_code = main()
    if exit_code == 0:
        print("\n✅ Program executed successfully!")
    else:
        print("\n❌ Program encountered errors!")
    exit(exit_code)
