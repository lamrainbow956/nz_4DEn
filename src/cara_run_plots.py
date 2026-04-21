#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
# Run inversion.
#
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

# ---------------------------- Import Packages --------------------------------
# Import python packages
import gc
import multiprocessing
# Import custom modules
from construct_grid import construct_grid
from construct_jacobian import construct_jacobian
from construct_flux_vec import construct_flux_vec
from construct_obs_vec import construct_obs_vec
from construct_prior_error_cov import construct_prior_error_cov
from construct_obs_error_cov import construct_obs_error_cov
from bayesinv import bayesinv
from post_process import post_process
from plot_output import plot_output
from util_funcs import read_configs, configure, debug
# -----------------------------------------------------------------------------

# -----------------------------------------------------------------------------
def run_inversion_scipts(year_month):
    """
    Run inversion scripts in sequence
    """
    year, month, config = year_month
    print(f"{year}_{month:02}")
    debug('step 0 config: {}'.format(str(config.keys())))
    config = configure(year, month, config)
#    debug('step 1 config: {}'.format(str(config.keys())))
#    construct_grid(year, month, config)
#    debug('step 2 config: {}'.format(str(config.keys())))
#    construct_jacobian(year, month, config)
#    debug('step 3 config: {}'.format(str(config.keys())))
#    construct_flux_vec(year, month, config)
#    debug('step 4 config: {}'.format(str(config.keys())))
#    construct_obs_vec(year, month, config)
#    construct_prior_error_cov(year, month, config)
#    construct_obs_error_cov(year, month, config)
    bayesinv(year, month, config)
    post_process(year, month, config)
    plot_output(year, month, config)
    gc.collect()

def run_inversion():
    """
    Run inversion
    """
    print('#~~~~~~~~~~~~~~~ Running CarbonWatch-NZ inversion ~~~~~~~~~~~~~~~#')
    # Read configuration file
    config = read_configs()
    # Configure months to run
    years = range(2023, 2023+1)
    months = range(8, 8+1)
    year_month_combinations = [(year, month, config) for year in years for month in months]
    use_multiprocessing = False
    if use_multiprocessing == True:
        num_processes = 20
        with multiprocessing.Pool(num_processes) as pool:
            pool.map(run_inversion_scipts, year_month_combinations)
    else:
        for year_month in year_month_combinations:
            run_inversion_scipts(year_month)
        
run_inversion()
# -----------------------------------------------------------------------------
