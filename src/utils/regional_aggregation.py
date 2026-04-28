"""
Regional aggregation utilities for carbon flux inversion.

This module provides functions to aggregate high-dimensional grid states
into a smaller number of eco-regions, making the inversion well-constrained.

Key functions:
- get_regional_aggregation_config: Read region definitions from grid.nc
- aggregate_flux_to_regions: Aggregate grid fluxes to regional fluxes
- expand_regions_to_grid: Expand regional fluxes back to grid scale (uniform)
- distribute_regions_to_grid_by_prior: Expand regional fluxes using prior flux spatial distribution
- aggregate_jacobian_columns: Aggregate Jacobian columns by region
- get_region_centroids: Compute centroid coordinates for each region
"""

import json
import numpy as np
import xarray as xr
import os
from typing import Dict, Tuple, List, Optional


def resolve_flux_aggregation_method(config: dict) -> str:
    """
    Resolve regional flux semantics for the current run.

    The experimental raw-observation path uses a sum-preserving regional state so
    that the same spatial shape operator S can expand the state back to the
    native grid without changing the regional total. Existing configs keep their
    current behavior unless they explicitly opt in.
    """
    if 'flux_aggregation_method' in config:
        return config['flux_aggregation_method']
    if config.get('use_raw_observation_operator', False):
        return 'sum'
    return 'mean'


def resolve_flux_redistribution_method(config: dict) -> str:
    """
    Resolve how regional posterior fluxes should be redistributed to land cells.

    This is distinct from the internal regional-state aggregation semantics used
    by the raw-observation operator. When custom region maps are defined in
    native-region space, the redistributed land-cell product should preserve the
    native-grid mean flux scale rather than the raw-operator sum semantics.
    """
    if 'flux_redistribution_method' in config:
        return config['flux_redistribution_method']

    region_data = _load_custom_region_map_data(config)
    if region_data is not None:
        declared_index_space = str(region_data.get('index_space', '')).strip().lower()
        if declared_index_space == 'native_region':
            return 'mean'

    return resolve_flux_aggregation_method(config)


def convert_region_map_to_shape_operator_regions(region_map: Dict[int, np.ndarray]) -> Dict[str, List[Dict[str, List[int]]]]:
    """
    Convert the internal {region_id: jacobian_indices} map into the structure
    expected by raw_observation_operator.build_region_shape_operator().
    """
    regions = []
    for region_id in sorted(region_map.keys()):
        indices = np.asarray(region_map[region_id], dtype=int)
        regions.append(
            {
                "region_id": int(region_id),
                "jacobian_indices": indices.tolist(),
            }
        )
    return {"regions": regions}


def _load_native_region_map(ds: xr.Dataset) -> Tuple[int, Dict[int, np.ndarray], Dict[int, float], np.ndarray]:
    """
    Build the native region->Jacobian-index map from the grid file `regidx`.

    Returns:
        n_regions_native
        native_region_map: {region_id: jac_indices}
        native_region_areas: {region_id: total_area}
        land_grididx: ordered land-grid IDs corresponding to Jacobian columns
    """
    if 'regidx' not in ds.variables:
        raise ValueError("grid.nc does not contain 'regidx' variable for regional aggregation")

    regidx = ds['regidx'].values
    land = ds['land'].values if 'land' in ds.variables else None
    area = ds['area'].values if 'area' in ds.variables else None

    unique_regions = np.unique(regidx[~np.isnan(regidx)]).astype(int)
    n_regions = len(unique_regions)

    if land is not None:
        land_mask = (land == 1)
        land_grididx = np.unique(ds['grididx'].values[land_mask])
        grididx_to_jac = {gid: idx for idx, gid in enumerate(land_grididx)}
    else:
        valid_mask = ~np.isnan(ds['grididx'].values)
        land_grididx = np.unique(ds['grididx'].values[valid_mask])
        grididx_to_jac = {gid: idx for idx, gid in enumerate(land_grididx)}

    grididx = ds['grididx'].values
    region_map: Dict[int, np.ndarray] = {}
    region_areas: Dict[int, float] = {}

    for reg_id in unique_regions:
        reg_mask = (regidx == reg_id)
        region_grididx = np.unique(grididx[reg_mask])
        jac_indices = [grididx_to_jac[gid] for gid in region_grididx if gid in grididx_to_jac]
        region_map[int(reg_id)] = np.array(jac_indices, dtype=int)
        region_areas[int(reg_id)] = float(np.sum(area[reg_mask])) if area is not None else float(len(jac_indices))

    return n_regions, region_map, region_areas, land_grididx


def _load_native_landcell_region_map(ds: xr.Dataset) -> Tuple[int, Dict[int, np.ndarray], Dict[int, float]]:
    """
    Build the native region -> flattened land-cell index map from the target grid.
    """
    if 'regidx' not in ds.variables:
        raise ValueError("grid.nc does not contain 'regidx' variable for regional redistribution")

    regidx = ds['regidx'].values
    land = ds['land'].values if 'land' in ds.variables else ~np.isnan(ds['grididx'].values)
    area = ds['area'].values if 'area' in ds.variables else None

    land_mask = (land == 1) if land.dtype != bool else land
    land_regidx = regidx[land_mask]
    unique_regions = np.unique(land_regidx[~np.isnan(land_regidx)]).astype(int)

    region_map: Dict[int, np.ndarray] = {}
    region_areas: Dict[int, float] = {}
    for reg_id in unique_regions:
        member_indices = np.where(land_regidx == reg_id)[0]
        region_map[int(reg_id)] = member_indices.astype(int)
        if area is not None:
            region_areas[int(reg_id)] = float(np.sum(area[(regidx == reg_id) & land_mask]))
        else:
            region_areas[int(reg_id)] = float(len(member_indices))

    return len(unique_regions), region_map, region_areas


def _resolve_region_map_file(config: dict) -> Optional[str]:
    region_map_file = config.get('region_map_file')
    if not region_map_file:
        return None

    if os.path.isabs(region_map_file):
        return region_map_file if os.path.exists(region_map_file) else None

    candidate = os.path.join(config.get('workflow_dir', ''), region_map_file)
    if os.path.exists(candidate):
        return candidate

    candidate = os.path.join(config.get('input_dir', ''), region_map_file)
    if os.path.exists(candidate):
        return candidate

    return None


def _load_custom_region_map_data(config: dict) -> Optional[dict]:
    region_map_file = _resolve_region_map_file(config)
    if region_map_file is None:
        return None

    with open(region_map_file, 'r', encoding='utf-8') as f:
        region_data = json.load(f)

    region_data['_resolved_path'] = region_map_file
    return region_data


def _resolve_custom_region_map(
    config: dict,
    native_region_map: Dict[int, np.ndarray],
    native_region_areas: Dict[int, float],
) -> Tuple[int, Dict[int, np.ndarray], Dict[int, float]]:
    """
    Resolve a custom region map when `region_map_file` is configured.

    Supported custom formats:
    - native-region merge map: values are lists of native region IDs (recommended for grid3 67->26)
      signaled by `index_space: native_region`, or auto-detected when all indices are < native region count.
    - direct Jacobian-index map: values are lists of Jacobian column indices.
    - native-equivalent map: if the file already matches the native region count and IDs, ignore it and
      keep the grid-file-derived native map. This preserves current grid3_smooth configs.
    """
    region_data = _load_custom_region_map_data(config)
    if region_data is None:
        return len(native_region_map), native_region_map, native_region_areas
    region_map_file = region_data['_resolved_path']

    custom_region_map = {
        int(k): np.array(v, dtype=int)
        for k, v in region_data.get('region_map', {}).items()
    }
    if not custom_region_map:
        return len(native_region_map), native_region_map, native_region_areas

    native_region_ids = set(native_region_map.keys())
    custom_region_ids = set(custom_region_map.keys())
    native_region_count = len(native_region_map)
    declared_index_space = str(region_data.get('index_space', '')).strip().lower()
    max_custom_index = max(int(np.max(v)) for v in custom_region_map.values() if len(v) > 0)

    if (
        region_data.get('n_regions') == native_region_count
        and custom_region_ids == native_region_ids
        and declared_index_space != 'native_region'
    ):
        return native_region_count, native_region_map, native_region_areas

    if declared_index_space == 'native_region' or max_custom_index < native_region_count:
        merged_region_map: Dict[int, np.ndarray] = {}
        merged_region_areas: Dict[int, float] = {}
        for new_region_id in sorted(custom_region_map):
            member_regions = custom_region_map[new_region_id]
            missing = [int(r) for r in member_regions if int(r) not in native_region_map]
            if missing:
                raise ValueError(
                    f"Custom region map {region_map_file} references native regions not present in grid: {missing}"
                )
            # For already-regional Jacobians (grid3 67 columns), custom maps merge native
            # Jacobian columns directly. Keep the native region IDs as the aggregation indices.
            merged_region_map[new_region_id] = np.unique(member_regions.astype(int))
            merged_region_areas[new_region_id] = float(sum(native_region_areas[int(r)] for r in member_regions))
        return len(merged_region_map), merged_region_map, merged_region_areas

    direct_region_areas = {reg_id: float(len(indices)) for reg_id, indices in custom_region_map.items()}
    return len(custom_region_map), custom_region_map, direct_region_areas


def get_regional_aggregation_config(config: dict) -> Tuple[int, np.ndarray, Dict]:
    """
    从 grid.nc 读取区域聚合配置，将网格聚合为 9 个区域。

    设计说明:
    - 使用 grid.nc 中的 regidx 变量定义 9 个生态区域
    - 返回每个区域包含的网格索引（用于 Jacobian 聚合）

    Args:
        config: Configuration dictionary

    Returns:
        n_regions: Number of regions (9)
        region_map: {region_id: [jac_grid_indices]}
        region_areas: {region_id: total_area}
    """
    input_dir = config.get('input_dir', '')

    # Support custom grid file path from config
    grid_file = config.get('grid_file', 'grid.nc')
    grid_path = os.path.join(input_dir, 'grid', grid_file)

    if not os.path.exists(grid_path):
        raise FileNotFoundError(f"Grid file not found: {grid_path}")

    ds = xr.open_dataset(grid_path)

    try:
        native_n_regions, native_region_map, native_region_areas, land_grididx = _load_native_region_map(ds)
        n_regions, region_map, region_areas = _resolve_custom_region_map(
            config,
            native_region_map=native_region_map,
            native_region_areas=native_region_areas,
        )

        print(f"  Regional aggregation: {len(land_grididx)} grids -> {n_regions} regions")
        for reg_id in sorted(region_map.keys()):
            print(f"    Region {reg_id}: {len(region_map[reg_id])} grids")

        return n_regions, region_map, region_areas

    finally:
        ds.close()


def get_regional_redistribution_config(config: dict) -> Tuple[int, Dict[int, np.ndarray], Dict[int, float]]:
    """
    Resolve a region -> target land-cell map for redistributing regional fluxes.

    This differs from `get_regional_aggregation_config()`, which returns indices
    in the native Jacobian/state space.
    """
    input_dir = config.get('input_dir', '')
    grid_file = config.get('prior_flux_grid_file') or config.get('grid_file', 'grid.nc')
    grid_path = os.path.join(input_dir, 'grid', grid_file)

    if not os.path.exists(grid_path):
        raise FileNotFoundError(f"Grid file not found: {grid_path}")

    ds = xr.open_dataset(grid_path)
    try:
        native_n_regions, native_region_map, native_region_areas = _load_native_landcell_region_map(ds)
        region_data = _load_custom_region_map_data(config)
        if region_data is None:
            return native_n_regions, native_region_map, native_region_areas

        custom_region_map = {
            int(k): np.array(v, dtype=int)
            for k, v in region_data.get('region_map', {}).items()
        }
        if not custom_region_map:
            return native_n_regions, native_region_map, native_region_areas

        declared_index_space = str(region_data.get('index_space', '')).strip().lower()
        max_custom_index = max(int(np.max(v)) for v in custom_region_map.values() if len(v) > 0)

        if declared_index_space == 'native_region' or max_custom_index < native_n_regions:
            merged_region_map: Dict[int, np.ndarray] = {}
            merged_region_areas: Dict[int, float] = {}
            for new_region_id in sorted(custom_region_map):
                member_regions = custom_region_map[new_region_id]
                missing = [int(r) for r in member_regions if int(r) not in native_region_map]
                if missing:
                    raise ValueError(
                        f"Custom region map {region_data['_resolved_path']} references native regions not present in grid: {missing}"
                    )
                merged_region_map[new_region_id] = np.unique(
                    np.concatenate([native_region_map[int(r)] for r in member_regions])
                ).astype(int)
                merged_region_areas[new_region_id] = float(
                    sum(native_region_areas[int(r)] for r in member_regions)
                )
            return len(merged_region_map), merged_region_map, merged_region_areas

        direct_region_areas = {reg_id: float(len(indices)) for reg_id, indices in custom_region_map.items()}
        return len(custom_region_map), custom_region_map, direct_region_areas
    finally:
        ds.close()


def aggregate_flux_to_regions(flux: np.ndarray, region_map: Dict, n_regions: int,
                               region_areas: Optional[Dict] = None,
                               aggregation_method: str = 'mean') -> np.ndarray:
    """
    将网格通量聚合为区域通量。

    Args:
        flux: 网格通量 (n_time, n_grid)
        region_map: {region_id: [jac_grid_indices]}
        n_regions: 区域数量
        region_areas: {region_id: area} - 区域面积权重 (unused, kept for backward compatibility)
        aggregation_method: 'mean' or 'sum'

    Returns:
        regional_flux: (n_time, n_regions)
    """
    n_time = flux.shape[0]
    regional_flux = np.zeros((n_time, n_regions))

    # 按区域 ID 排序
    sorted_region_ids = sorted(region_map.keys())

    for i, reg_id in enumerate(sorted_region_ids):
        jac_indices = region_map[reg_id]
        if len(jac_indices) == 0:
            continue

        if aggregation_method == 'mean':
            # 简单平均
            regional_flux[:, i] = np.mean(flux[:, jac_indices], axis=1)
        elif aggregation_method == 'sum':
            # 总和
            regional_flux[:, i] = np.sum(flux[:, jac_indices], axis=1)
        else:
            raise ValueError(f"Unknown aggregation_method: {aggregation_method}")

    return regional_flux


def expand_regions_to_grid(regional_flux: np.ndarray, region_map: Dict,
                            n_grid: int) -> np.ndarray:
    """
    将区域通量扩展回网格尺度（用于与 Jacobian 相乘）。

    Args:
        regional_flux: (n_time, n_regions)
        region_map: {region_id: [jac_grid_indices]}
        n_grid: 完整网格数量

    Returns:
        grid_flux: (n_time, n_grid)
    """
    n_time = regional_flux.shape[0]
    grid_flux = np.zeros((n_time, n_grid))

    sorted_region_ids = sorted(region_map.keys())

    for i, reg_id in enumerate(sorted_region_ids):
        jac_indices = region_map[reg_id]
        if len(jac_indices) == 0:
            continue
        # 将区域值赋给该区域内的所有网格
        grid_flux[:, jac_indices] = regional_flux[:, i:i+1]

    return grid_flux


def _normalize_template(template: np.ndarray) -> Optional[np.ndarray]:
    """Normalize a non-negative template into spatial weights."""
    template = np.asarray(template, dtype=float)
    total = float(template.sum())
    if total <= 0.0:
        return None
    return template / total


def distribute_regions_to_grid_by_prior(regional_flux: np.ndarray, region_map: Dict,
                                         n_grid: int, prior_flux_grid: np.ndarray,
                                         time_indices: np.ndarray = None,
                                         aggregation_method: str = 'mean') -> np.ndarray:
    """
    将区域通量分配回网格尺度，使用 prior flux 的空间分布作为权重。

    这个方法保持区域通量总量不变，同时按照 prior flux 的空间分布模式分配到网格。

    Args:
        regional_flux: (n_time, n_regions) - 区域通量
        region_map: {region_id: [jac_grid_indices]} - 区域到网格的映射
        n_grid: 完整网格数量
        prior_flux_grid: (n_time_full, n_grid) - Prior 通量网格数据，用于获取空间分布权重
        time_indices: (n_time,) - 时间索引，用于从 prior_flux_grid 提取对应时间步

    Returns:
        grid_flux: (n_time, n_grid) - 分配后的网格通量
    """
    n_time, _ = regional_flux.shape
    grid_flux = np.zeros((n_time, n_grid))

    sorted_region_ids = sorted(region_map.keys())

    # 获取时间索引
    if time_indices is None:
        time_indices = np.arange(n_time)

    for i, reg_id in enumerate(sorted_region_ids):
        jac_indices = region_map[reg_id]
        if len(jac_indices) == 0:
            continue

        monthly_template = np.abs(prior_flux_grid[:, jac_indices]).mean(axis=0)
        monthly_weights = _normalize_template(monthly_template)
        uniform_weights = np.ones(len(jac_indices), dtype=float) / len(jac_indices)

        for row, time_idx in enumerate(time_indices):
            local_template = np.abs(prior_flux_grid[time_idx, jac_indices])
            weights = _normalize_template(local_template)
            if weights is None:
                weights = monthly_weights if monthly_weights is not None else uniform_weights
            if aggregation_method == 'mean':
                scale = float(len(jac_indices))
            elif aggregation_method == 'sum':
                scale = 1.0
            else:
                raise ValueError(f"Unknown aggregation_method: {aggregation_method}")
            grid_flux[row, jac_indices] = regional_flux[row, i] * scale * weights

    return grid_flux


def aggregate_jacobian_columns(jacobian_H: np.ndarray, region_map: Dict,
                                n_regions: int, n_time_steps: int,
                                aggregation_method: str = 'sum') -> np.ndarray:
    """
    聚合 Jacobian 列按区域。

    Jacobian H 的形状为 (n_obs, n_time * n_grid)，其中每一列对应一个 (time, grid) 对。
    聚合后形状为 (n_obs, n_time * n_regions)。

    Args:
        jacobian_H: Jacobian matrix (n_obs, n_time * n_grid)
        region_map: {region_id: [jac_grid_indices]}
        n_regions: 区域数量
        n_time_steps: 时间步数
        aggregation_method: 'mean' or 'sum'

    Returns:
        H_regional: (n_obs, n_time * n_regions)
    """
    n_obs, H_cols = jacobian_H.shape

    # 验证列数
    expected_cols = n_time_steps * len(region_map[0]) if region_map else 0
    for reg_id, indices in region_map.items():
        expected_cols = max(expected_cols, n_time_steps * len(indices))

    # 实际列数应该是 n_time * n_grid
    n_grid_total = H_cols // n_time_steps

    H_regional = np.zeros((n_obs, n_time_steps * n_regions))

    sorted_region_ids = sorted(region_map.keys())

    for t in range(n_time_steps):
        for i, reg_id in enumerate(sorted_region_ids):
            jac_indices = region_map[reg_id]
            if len(jac_indices) == 0:
                continue

            # Jacobian 列索引
            col_start = t * n_grid_total

            # 聚合该区域内所有网格的 Jacobian 列
            col_indices = col_start + np.array(jac_indices)
            if aggregation_method == 'mean':
                # 平均（适合灵敏度）
                H_regional[:, t * n_regions + i] = np.mean(
                    jacobian_H[:, col_indices], axis=1
                )
            elif aggregation_method == 'sum':
                # 总和（适合通量）
                H_regional[:, t * n_regions + i] = np.sum(
                    jacobian_H[:, col_indices], axis=1
                )
            else:
                raise ValueError(f"Unknown aggregation_method: {aggregation_method}")

    return H_regional


def get_region_centroids(config: dict, region_map: Dict = None) -> List[Tuple[float, float]]:
    """
    计算每个区域的质心坐标。

    Args:
        config: Configuration dictionary
        region_map: {region_id: [jac_grid_indices]} (optional, will load from grid.nc if not provided)

    Returns:
        centroids: [(lat, lon), ...] for each region
    """
    input_dir = config.get('input_dir', '')
    grid_file = config.get('grid_file', 'grid.nc')
    grid_path = os.path.join(input_dir, 'grid', grid_file)

    if not os.path.exists(grid_path):
        raise FileNotFoundError(f"Grid file not found: {grid_path}")

    ds = xr.open_dataset(grid_path)

    try:
        lat_full = ds['lat'].values
        lon_full = ds['lon'].values
        grididx = ds['grididx'].values
        land = ds.get('land', xr.DataArray(np.ones_like(grididx)))

        # 获取区域映射
        if region_map is None:
            _, region_map, _ = get_regional_aggregation_config(config)

        # 创建 grididx -> (lat_idx, lon_idx) 映射
        land_mask = (land.values if hasattr(land, 'values') else land) == 1
        land_grididx = np.unique(grididx[land_mask])

        # 获取每个 grididx 对应的 (lat, lon)
        grididx_to_coords = {}
        for i, lat_idx in enumerate(range(len(lat_full))):
            for j, lon_idx in enumerate(range(len(lon_full))):
                gid = grididx[lat_idx, lon_idx]
                if gid in land_grididx and gid not in grididx_to_coords:
                    grididx_to_coords[gid] = (lat_full[lat_idx], lon_full[lon_idx])

        # 计算每个区域的质心
        centroids = []
        sorted_region_ids = sorted(region_map.keys())

        for reg_id in sorted_region_ids:
            jac_indices = region_map[reg_id]
            if len(jac_indices) == 0:
                centroids.append((0.0, 0.0))
                continue

            # 获取该区域所有网格的坐标
            coords = [grididx_to_coords[land_grididx[idx]] for idx in jac_indices
                     if land_grididx[idx] in grididx_to_coords]

            if coords:
                lat_mean = np.mean([c[0] for c in coords])
                lon_mean = np.mean([c[1] for c in coords])
                centroids.append((lat_mean, lon_mean))
            else:
                centroids.append((0.0, 0.0))

        return centroids

    finally:
        ds.close()
