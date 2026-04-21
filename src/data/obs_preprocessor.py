import logging
import os
from typing import Tuple

import xarray as xr

logger = logging.getLogger(__name__)


class ObsPreprocessor:
    """Load and optionally aggregate observation inputs."""

    SUPPORTED_RESOLUTIONS = ['1h', '3h', '6h']

    def __init__(self, config: dict):
        self.config = config
        self.resolution_hours, self.do_aggregation = self._parse_resolution()
        self.input_dir = config.get('input_dir', '')

    def _parse_resolution(self) -> Tuple[int, bool]:
        obs_agg = self.config.get('obs_agg', '3h').lower().strip()
        resolution_map = {
            '1h': (1, False),
            '3h': (3, True),
            '6h': (6, True),
        }
        if obs_agg not in resolution_map:
            raise ValueError(
                f"不支持的 obs_agg 配置: {self.config.get('obs_agg')}; "
                f"有效值: {self.SUPPORTED_RESOLUTIONS}"
            )
        hours, do_agg = resolution_map[obs_agg]
        logger.info("Observation resolution: %sh, aggregate=%s", hours, do_agg)
        return hours, do_agg

    def load_observations(self) -> xr.Dataset:
        logger.info("Loading observations...")
        obs_raw = self._read_native_observations()
        if self.do_aggregation:
            return self._aggregate_observations(obs_raw)
        logger.info("Using native 1h observations without aggregation")
        return obs_raw

    def _read_native_observations(self) -> xr.Dataset:
        obs_path = self._resolve_observation_path()
        if not os.path.exists(obs_path):
            raise FileNotFoundError(f"Observation file does not exist: {obs_path}")
        obs_raw = xr.open_dataset(obs_path)
        logger.info("Loaded observations from %s with sizes %s", obs_path, obs_raw.sizes)
        return obs_raw

    def _resolve_observation_path(self) -> str:
        biosynth_type = self.config.get('biosynthType', 'None')
        if biosynth_type != 'None':
            return os.path.join(
                self.input_dir,
                'observations',
                'synthetic',
                f'synth_{biosynth_type}.nc',
            )
        return os.path.join(self.input_dir, 'observations', 'observations.nc')

    def _aggregate_observations(self, obs: xr.Dataset) -> xr.Dataset:
        obs = obs.sortby('obs_time')
        freq = f'{self.resolution_hours}h'
        logger.info("Aggregating observations to %s", freq)
        if 'obs_time' in obs.dims:
            obs_agg = obs.resample(obs_time=freq).mean()
        elif 'time' in obs.dims:
            obs_agg = obs.resample(time=freq).mean()
        else:
            raise ValueError("Observation data must contain 'obs_time' or 'time'")
        logger.info("Observation aggregation complete: %s", obs_agg.sizes)
        return obs_agg

    def load_jacobian(self) -> xr.Dataset:
        logger.info("Loading Jacobian...")
        if self.resolution_hours == 1:
            jac_path = os.path.join(self.input_dir, 'jacobian', 'jacobian_1h.nc')
        else:
            jac_path = os.path.join(
                self.input_dir,
                'jacobian',
                f'jacobian_{self.resolution_hours}h.nc',
            )
        if not os.path.exists(jac_path):
            logger.warning("Jacobian file %s missing, aggregating from 1h", jac_path)
            return self._aggregate_jacobian_from_1h()
        jacobian = xr.open_dataset(jac_path)
        logger.info("Loaded Jacobian from %s with sizes %s", jac_path, jacobian.sizes)
        return jacobian

    def _aggregate_jacobian_from_1h(self) -> xr.Dataset:
        jac_1h_path = os.path.join(self.input_dir, 'jacobian', 'jacobian_1h.nc')
        if not os.path.exists(jac_1h_path):
            raise FileNotFoundError(
                f"1h Jacobian file does not exist: {jac_1h_path}"
            )
        jac_1h = xr.open_dataset(jac_1h_path)
        freq = f'{self.resolution_hours}h'
        if 'time' in jac_1h.dims:
            jac_agg = jac_1h.resample(time=freq).mean()
        else:
            raise ValueError("Jacobian data must contain 'time'")
        logger.info("Jacobian aggregation complete: %s", jac_agg.sizes)
        return jac_agg
