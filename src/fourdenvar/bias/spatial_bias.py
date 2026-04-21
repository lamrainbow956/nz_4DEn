"""
空间偏差模型

按 biome 类型应用不同的相对偏差参数，缩放为 (1 + beta)
"""

import numpy as np
from typing import List
from .base import BiasModel


class SpatialBiasModel(BiasModel):
    """
    空间偏差模型

    每个 biome 类型一个偏差参数
    """

    DEFAULT_BIOMES = ('dairy', 'EBF', 'ENF', 'sheep_beef', 'shrub')

    def __init__(self,
                 biome_map: np.ndarray,
                 biome_names: List[str] = None):
        """
        Args:
            biome_map: biome 类型地图 (n_lat, n_lon) 字符串数组
            biome_names: biome 类型列表（可选，默认使用 DEFAULT_BIOMES）
        """
        super().__init__()
        self.biome_map = biome_map
        self.biome_names = biome_names or list(self.DEFAULT_BIOMES)
        self._biome_indices = self._precompute_indices()

    def _precompute_indices(self) -> dict:
        """预计算每个 biome 的网格索引"""
        indices = {}
        for i, biome in enumerate(self.biome_names):
            indices[biome] = np.where(self.biome_map == biome)
        return indices

    def apply(self, flux: np.ndarray) -> np.ndarray:
        """应用空间偏差订正"""
        if not self.is_enabled():
            return flux

        result = flux.copy()

        # Handle both 2D (n_lat, n_lon) and 3D (n_time, n_lat, n_lon) flux arrays
        if flux.ndim == 2:
            for i, biome in enumerate(self.biome_names):
                lat_idx, lon_idx = self._biome_indices[biome]
                result[lat_idx, lon_idx] *= (1.0 + self.beta[i])
        elif flux.ndim == 3:
            for i, biome in enumerate(self.biome_names):
                lat_idx, lon_idx = self._biome_indices[biome]
                result[:, lat_idx, lon_idx] *= (1.0 + self.beta[i])
        else:
            raise ValueError(f"Expected 2D or 3D flux array, got {flux.ndim}D")

        return result

    def get_beta_size(self) -> int:
        return len(self.biome_names)
