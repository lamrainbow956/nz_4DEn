"""
EnKF 批量模式适配器

将原有的 bayesinv_enkf.py 函数包装为 Assimilator 接口
"""

import os
import sys
from typing import Dict, Any, Optional
import numpy as np

from .base import Assimilator, AssimilationConfig, AssimilationResult

src_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)


class EnKFAssimilator(Assimilator):
    """EnKF 批量模式适配器

    包装原有的 bayesinv_enkf() 函数
    """

    def __init__(self, config: Optional[AssimilationConfig] = None):
        super().__init__(config)

    @classmethod
    def required_config_keys(cls) -> list:
        return ['output_dir', 'name', 'n_members']

    def run(self, year: int, month: int, config: AssimilationConfig) -> AssimilationResult:
        """运行 EnKF 批量反演

        Args:
            year: 年份
            month: 月份
            config: 同化配置

        Returns:
            result: 同化结果
        """
        from bayesinv_enkf import bayesinv_enkf

        legacy_config = self._build_legacy_config(config, year, month)

        bayesinv_enkf(year, month, legacy_config)

        output_dir = legacy_config['output_dir']
        name = legacy_config['name']

        import xarray as xr
        post_flux_path = os.path.join(output_dir, f"{name}/post_flux.nc")

        ds = xr.open_dataset(post_flux_path)
        posterior_flux = ds['NEE'].values.copy()

        posterior_unc = np.zeros_like(posterior_flux)
        if 'NEE_unc' in ds.data_vars:
            posterior_unc = ds['NEE_unc'].values.copy()
        ds.close()

        # 加载诊断信息（如果存在）
        diagnostics = {}
        diag_path = os.path.join(output_dir, f"{name}/enkf_diagnostics.nc")
        if os.path.exists(diag_path):
            try:
                diag_ds = xr.open_dataset(diag_path)
                for var in diag_ds.data_vars:
                    diagnostics[var] = float(diag_ds[var].values)
                diag_ds.close()
            except Exception:
                pass

        return AssimilationResult(
            posterior_flux=posterior_flux,
            posterior_uncertainty=posterior_unc,
            diagnostics=diagnostics,
            metadata={
                'method': 'enkf',
                'year': year,
                'month': month,
                'n_members': config.n_members,
            }
        )

    def _build_legacy_config(
        self,
        assim_config: AssimilationConfig,
        year: int,
        month: int
    ) -> Dict[str, Any]:
        """构建原有 bayesinv_enkf() 需要的配置字典"""
        legacy = dict(assim_config.extra_config)

        legacy.update({
            'n_members': assim_config.n_members,
            'enkf': True,
            'use_cycling': False,
            'localization_cutoff': assim_config.localization_cutoff,
            'inflation_factor': assim_config.inflation_factor,
        })

        return legacy
