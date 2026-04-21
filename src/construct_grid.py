#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
# Construct inversion grid.
#
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

# ---------------------------- Import Packages --------------------------------
# Import python packages
import os
import xarray as xr
# Import custom modules
from util_funcs import save
# -----------------------------------------------------------------------------

# -----------------------------------------------------------------------------
def construct_grid(year, month, config):
    """
    Construct inversion grid
    """
    print('...constructing grid...')
    # Load grid
    grid = xr.open_dataset(config['input_dir'] + "grid/grid.nc")
    # Save grid
    if not os.path.exists(config['output_dir'] + f"{config['name']}/"):
        os.makedirs(config['output_dir'] + f"{config['name']}/")
    save(grid, 'grid', config)
# -----------------------------------------------------------------------------
