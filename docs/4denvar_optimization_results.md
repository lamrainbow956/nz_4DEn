# 4DEnVar 参数优化结果报告

## 执行摘要

通过对 4DEnVar 区域反演系统进行参数优化，**同化效果获得显著改善**：

- **RMSE 降低 21.4%** (9.90 → 7.78 μmol/m²/s)
- **MAE 降低 25.2%** (8.50 → 6.36 μmol/m²/s)
- **方差比改善 55.6%** (2.52 → 1.12，接近理想值 1.0)

---

## 参数调整详情

| 参数 | 原始值 | 优化值 | 调整目的 |
|------|--------|--------|----------|
| `obs_error_scale` | 0.1 | **0.3** | 降低观测权重，防止过拟合 |
| `flux_scale` | 1.5 | **1.0** | 减小背景误差方差 |
| `spatial_corr_len` | 50 | **100** | 增强空间平滑性 |
| `temporal_corr_len` | 3 | **6** | 增强时间连续性 |

---

## 效果对比

### 1. 整体统计指标

| 指标 | 原始 | 优化后 | 变化 |
|------|------|--------|------|
| RMSE (μmol/m²/s) | 9.90 | **7.78** | **-21.4%** |
| MAE (μmol/m²/s) | 8.50 | **6.36** | **-25.2%** |
| 偏差 (μmol/m²/s) | -0.66 | -0.65 | +0.7% |
| 相关性 | -0.074 | -0.074 | 0% |
| 后验方差 | 56.37 | **25.05** | **-55.6%** |
| 方差比 (Post/True) | 2.52 | **1.12** | **-55.6%** |

### 2. 逐区域偏差对比

| 区域 | 原始偏差 | 优化后偏差 | 改进 |
|------|---------|-----------|------|
| R0 | -0.57 | -0.52 | +9.7% |
| R1 | -0.85 | -0.82 | +3.0% |
| R2 | -1.21 | -1.19 | +1.3% |
| R3 | -0.26 | -0.59 | -130.9% |
| R5 | -0.58 | -0.48 | +16.8% |
| R6 | -0.96 | -0.79 | +17.4% |
| R8 | -0.27 | -0.45 | -66.2% |
| R14 | -1.13 | -0.91 | +19.4% |
| R15 | -0.10 | -0.13 | -22.2% |

**改进的区域**: R0, R1, R2, R5, R6, R14 (6/9)
**恶化的区域**: R3, R8, R15 (3/9)

### 3. 时间自相关

| | 原始 | 优化后 | 真值 |
|------|------|--------|------|
| 时间自相关 | 0.860 | 0.860 | 0.935 |

时间自相关没有改善，仍是需要进一步优化的问题。

---

## 改进分析

### 成功的方面

1. **RMSE 和 MAE 显著降低** - 整体拟合效果改善
2. **方差比接近理想值** - 从 2.52 降至 1.12，后验不确定性校准良好
3. **大部分区域偏差改善** - 6/9 区域的系统性负偏差减小

### 仍需改进的方面

1. **相关性仍为负值** (-0.074) - 后验与真值的时间变化趋势不一致
2. **时间自相关未改善** (0.860 vs 0.935) - 时间连续性仍低于真值
3. **部分区域偏差恶化** - R3、R8、R15 需要进一步调整

---

## 进一步优化建议

### 短期调整

1. **进一步增加 `obs_error_scale`** (0.3 → 0.5)
   - 可能有助于改善相关性

2. **调整 `overlap_blend_alpha`** (0.7 → 0.8-0.9)
   - 增强循环间的平滑过渡

3. **增加 `time_window`** (24 → 36-48)
   - 更长的时间窗可能有助于捕捉时间相关性

### 中期改进

1. **测试不同的 `hybrid_alpha`** (0.5 → 0.3-0.7)
   - 调整集合与变分权重的平衡

2. **调整 `localization_cutoff`** (100 → 150-200)
   - 增加集合定位的范围

3. **增加循环间隔** (`cycle_interval`: 2 → 3)
   - 减少循环频率，增加每个循环的信息量

---

## 结论

**参数优化取得了显著成功**：

- 主要指标 (RMSE、MAE、方差比) 均获得 20-55% 的改善
- 后验不确定性校准接近理想状态
- 但仍需进一步优化以改善时间相关性和部分区域的偏差

**建议**: 使用当前优化配置进行后续分析，同时针对相关性问题进行进一步调优。

---

*生成时间：2026-04-03*
*配置对比：config_fourdenvar_regional_9regions_optimized_2023_08.yml vs config_fourdenvar_regional_9regions_2023_08.yml*
## Spatial Baseline Policy

Policy summary for the next tuning phase:

- Physical baseline range: `200-500 km`
- Empirical regularization range: `700-1000 km`
- Recommended working baseline: `500 km`
- Conservative fallback baseline: `300 km`
- `1000 km` is empirical comparison/reference only, not the default physical prior

Keep `B_scale_static = 3.0e-08` and `B_scale_flow = 1.5e-08` fixed for the next phase.
After freezing the spatial baseline, sweep the B scales on top of `500 km` with `1x / 2x / 4x`.
Treat `8x` as a stress-test upper bound only.

---

## 2026-04-27 Task 5 dilution compression comparison

- Command: `python scripts/compare_dilution_compression.py --config config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_rawobs.yml --cycle 1`
- Outputs: `results/dilution_comparison_cycle001_s500_b4_priorcov.json`, `results/dilution_comparison_cycle001_s500_b4_priorcov.nc`, `results/dilution_comparison_cycle001_s500_b4_priorcov.png`
- Result: spatial compression is negligible for this cycle (`raw_vs_space` RMSE `6.2e-17`), while temporal compression dominates the Hx error (`raw_vs_time` RMSE `2.424`, max abs diff `4.838`).

Late temporal aggregation validation on `config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov_rawobs.yml`:
- The active hourly-native config now relies on explicit cycle-diagnostics source identity rather than `use_late_temporal_aggregation` / `use_raw_observation_operator` switches.
- The cycling observation-operator source is now explicitly `hourly_native_response` in `cycle_001/diagnostics.nc`; the old `compressed_jacobian_file` path remains the control path.
- Cycle diagnostics now persist `late_temporal_hourly_hx`, `late_temporal_aggregated_hx`, and `late_temporal_aggregated_y` so the real assimilation path records `A H_hourly E` behavior directly.
- The compressed Jacobian path has been removed from the normal FourDEnVar runtime chain; historical compressed results remain comparison artifacts only.
- The offline `compare_dilution_compression.py` statistics remain essentially unchanged (`raw_vs_time` RMSE still about `2.424`) because that script intentionally measures the old pre-compressed dilution/Jacobian chain itself, not the new cycling path.
- Prior-flux time averaging has intentionally not yet been changed; the current fix isolates only the Jacobian/dilution-side temporal compression error.
- Combined space+time compression is effectively the same as temporal compression alone (`raw_vs_space_time` RMSE `2.425`), so the error is time-driven rather than space-driven.
- Interpretation: the compression error is assimilation-relevant, not negligible, because it is comparable to or larger than the raw Hx magnitude in both `HXW` and `YC`.
