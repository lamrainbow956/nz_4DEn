"""
Cycling EnSRF 适配器

将原有的 enkf.cycling_enkf 模块包装为 Assimilator 接口
"""

import os
import sys
from typing import Dict, Any, Optional
import numpy as np

from .base import Assimilator, AssimilationConfig, AssimilationResult

src_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)


class CyclingEnKFAssimilator(Assimilator):
    """Cycling EnSRF 适配器

    包装原有的 cycling_ensrf() 函数
    """

    def __init__(self, config: Optional[AssimilationConfig] = None):
        super().__init__(config)

    @classmethod
    def required_config_keys(cls) -> list:
        return ['output_dir', 'name', 'window_length', 'cycle_interval']

    def run(self, year: int, month: int, config: AssimilationConfig) -> AssimilationResult:
        """运行 Cycling EnSRF 反演

        Args:
            year: 年份
            month: 月份
            config: 同化配置

        Returns:
            result: 同化结果
        """
        from enkf.cycling_enkf import cycling_ensrf

        legacy_config = self._build_legacy_config(config, year, month)

        cycling_ensrf(year, month, legacy_config)

        output_dir = legacy_config['output_dir']
        name = legacy_config['name']

        import xarray as xr
        combined_path = os.path.join(output_dir, f"{name}/post_flux_combined.nc")

        ds = xr.open_dataset(combined_path)
        posterior_flux = ds['NEE'].values.copy()
        posterior_unc = np.zeros_like(posterior_flux)
        ds.close()

        # 加载诊断信息
        diagnostics = {}
        diag_path = os.path.join(output_dir, f"{name}/cycling_diagnostics.nc")
        if os.path.exists(diag_path):
            try:
                diag_ds = xr.open_dataset(diag_path)
                diagnostics['n_cycles'] = int(diag_ds['cycle'].sizes.get('cycle', 0))
                diag_ds.close()
            except Exception:
                pass

        return AssimilationResult(
            posterior_flux=posterior_flux,
            posterior_uncertainty=posterior_unc,
            diagnostics=diagnostics,
            metadata={
                'method': 'cycling_enkf',
                'year': year,
                'month': month,
                'window_length': config.window_length,
                'cycle_interval': config.cycle_interval,
            }
        )

    def _build_legacy_config(
        self,
        assim_config: AssimilationConfig,
        year: int,
        month: int
    ) -> Dict[str, Any]:
        """构建原有 cycling_ensrf() 需要的配置字典"""
        legacy = dict(assim_config.extra_config)

        legacy.update({
            'enkf': True,
            'use_cycling': True,
            'window_length': assim_config.window_length,
            'cycle_interval': assim_config.cycle_interval,
            'n_members': assim_config.n_members,
            'localization_cutoff': assim_config.localization_cutoff,
            'inflation_factor': assim_config.inflation_factor,
            'overlap_blend_alpha': assim_config.extra_config.get('overlap_blend_alpha', 0.7),
        })

        return legacy
