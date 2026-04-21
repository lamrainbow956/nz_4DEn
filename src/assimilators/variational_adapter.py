"""
变分贝叶斯同化适配器

将原有的 bayesinv.py 函数包装为 Assimilator 接口
"""

import os
import sys
from typing import Dict, Any, Optional
import numpy as np

from .base import Assimilator, AssimilationConfig, AssimilationResult

src_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)


class VariationalAssimilator(Assimilator):
    """变分贝叶斯同化适配器

    包装原有的 bayesinv() 函数，提供统一的 Assimilator 接口
    """

    def __init__(self, config: Optional[AssimilationConfig] = None):
        super().__init__(config)

    @classmethod
    def required_config_keys(cls) -> list:
        return ['output_dir', 'name']

    def run(self, year: int, month: int, config: AssimilationConfig) -> AssimilationResult:
        """运行变分贝叶斯反演

        Args:
            year: 年份
            month: 月份
            config: 同化配置

        Returns:
            result: 同化结果
        """
        from bayesinv import bayesinv

        legacy_config = self._build_legacy_config(config, year, month)

        bayesinv(year, month, legacy_config)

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

        return AssimilationResult(
            posterior_flux=posterior_flux,
            posterior_uncertainty=posterior_unc,
            metadata={
                'method': 'variational',
                'year': year,
                'month': month,
            }
        )

    def _build_legacy_config(
        self,
        assim_config: AssimilationConfig,
        year: int,
        month: int
    ) -> Dict[str, Any]:
        """构建原有 bayesinv() 需要的配置字典

        Args:
            assim_config: 新配置对象
            year: 年份
            month: 月份

        Returns:
            legacy_config: 原有格式的字典
        """
        legacy = dict(assim_config.extra_config)

        legacy.update({
            'optchi2': assim_config.extra_config.get('optchi2', True),
            'sd_scale': assim_config.extra_config.get('sd_scale', 'obs'),
            'use_regional_aggregation': assim_config.extra_config.get('use_regional_aggregation', False),
        })

        return legacy
