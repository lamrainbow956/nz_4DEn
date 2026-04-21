"""
4D 状态向量模块

StateVector dataclass 封装通量和偏差参数
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple, Dict
import numpy as np
import xarray as xr


@dataclass
class StateVector:
    """
    4D 状态向量（通量 + 偏差参数）

    设计原则:
    - 通量和偏差参数作为独立字段，类型清晰
    - to_flat() 用于优化器输入（1D 向量）
    - from_flat() 用于从优化结果重建
    """

    # === 通量部分（必需）===
    flux: np.ndarray           # shape: (n_time, n_grid)
    time_coords: np.ndarray    # shape: (n_time,) datetime64
    grid_coords: np.ndarray    # shape: (n_grid,) (lat, lon) tuples

    # === 偏差参数（可选，用于 ECV）===
    beta_scalar: Optional[float] = None
    beta_spatial: Optional[np.ndarray] = None    # shape: (n_biomes,)
    beta_temporal: Optional[np.ndarray] = None   # shape: (n_hours,)

    # === 元数据 ===
    biome_names: Tuple[str, ...] = field(default_factory=lambda:
                                         ('dairy', 'EBF', 'ENF', 'sheep_beef', 'shrub'))
    n_hours_temporal: int = field(default=24)

    # === 属性 ===
    @property
    def n_time(self) -> int:
        return len(self.time_coords)

    @property
    def n_grid(self) -> int:
        return len(self.grid_coords)

    @property
    def n_flux(self) -> int:
        """通量状态维度"""
        return self.n_time * self.n_grid

    @property
    def n_bias(self) -> int:
        """偏差状态维度"""
        n = 0
        if self.beta_scalar is not None:
            n += 1
        if self.beta_spatial is not None:
            n += len(self.beta_spatial)
        if self.beta_temporal is not None:
            n += len(self.beta_temporal)
        return n

    @property
    def n_total(self) -> int:
        """总状态维度"""
        return self.n_flux + self.n_bias

    # === 转换方法 ===
    def to_flat(self) -> np.ndarray:
        """
        展平为 1D 向量（用于优化器）

        Returns:
            flat: np.ndarray (n_total,)
                  [flux_flat, beta_scalar, beta_spatial, beta_temporal]
        """
        parts = [self.flux.flatten()]
        if self.beta_scalar is not None:
            parts.append(np.array([self.beta_scalar]))
        if self.beta_spatial is not None:
            parts.append(self.beta_spatial)
        if self.beta_temporal is not None:
            parts.append(self.beta_temporal)
        return np.concatenate(parts)

    @classmethod
    def from_flat(cls,
                  flat: np.ndarray,
                  time_coords: np.ndarray,
                  grid_coords: np.ndarray,
                  bias_config: Optional[Dict] = None) -> 'StateVector':
        """
        从 1D 向量构建 StateVector

        Args:
            flat: 1D 向量 (n_total,)
            time_coords: 时间坐标
            grid_coords: 网格坐标
            bias_config: 偏差配置（用于解析各部分长度）

        Returns:
            state: StateVector
        """
        n_time = len(time_coords)
        n_grid = len(grid_coords)
        n_flux = n_time * n_grid

        # 提取通量部分
        flux_flat = flat[:n_flux]
        flux = flux_flat.reshape(n_time, n_grid)

        # 解析偏差部分
        idx = n_flux
        beta_scalar = None
        beta_spatial = None
        beta_temporal = None

        if bias_config:
            if bias_config.get('scalar_enabled', False):
                beta_scalar = flat[idx]
                idx += 1

            if bias_config.get('spatial_enabled', False):
                biome_names = bias_config.get('biome_names', [])
                n_biomes = len(biome_names)
                beta_spatial = flat[idx:idx+n_biomes]
                idx += n_biomes

            if bias_config.get('temporal_enabled', False):
                n_hours = bias_config.get('n_hours', 24)
                beta_temporal = flat[idx:idx+n_hours]
                idx += n_hours

        return cls(
            flux=flux,
            time_coords=time_coords,
            grid_coords=grid_coords,
            beta_scalar=beta_scalar,
            beta_spatial=beta_spatial,
            beta_temporal=beta_temporal,
            biome_names=tuple(bias_config.get('biome_names', [])) if bias_config else None,
            n_hours_temporal=bias_config.get('n_hours', 24) if bias_config else 24
        )

    def to_xarray(self) -> xr.Dataset:
        """转换为 xarray Dataset（用于输出）"""
        # 处理 grid_coords：如果是 (lat, lon) 元组数组，需要拆分
        if self.grid_coords.ndim == 1 and len(self.grid_coords) > 0:
            if isinstance(self.grid_coords[0], tuple):
                # 拆分 lat 和 lon
                lats = [c[0] for c in self.grid_coords]
                lons = [c[1] for c in self.grid_coords]
                coords = {
                    'time': self.time_coords,
                    'grid': np.arange(len(self.grid_coords)),
                    'lat': ('grid', lats),
                    'lon': ('grid', lons),
                }
            else:
                coords = {
                    'time': self.time_coords,
                    'grid': self.grid_coords,
                }
        else:
            coords = {
                'time': self.time_coords,
                'grid': np.arange(len(self.grid_coords)),
            }

        return xr.Dataset(
            data_vars={
                'NEE': (['time', 'grid'], self.flux),
            },
            coords=coords
        )
