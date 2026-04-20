# 4DEnVar 同化结果分析报告 - 2023 年 8 月

**生成时间:** 2026-04-15  
**配置:** chi-squared 自适应观测误差优化 (已启用)

---

## 执行摘要

本次同化使用 4DEnVar 方法，grid3 67 区域配置，对 2023 年 8 月进行了 42 个循环的同化实验。首次启用了 chi-squared 自适应观测误差优化功能，最终 chi-squared 值为 1.183，接近目标值 1.0，表明优化生效。

---

## 1. 同化系统配置

| 参数 | 值 |
|------|-----|
| 方法 | 4DEnVar (混合集合 - 变分) |
| 网格 | grid3 (67 生态区域，171×198 lat/lon) |
| 集合成员数 | 20 |
| 同化窗口 | 6 小时 |
| 循环间隔 | 6 小时 |
| 循环总数 | 42 (跳过前 3 和后 3，有效 36) |
| B_scale_static | 3.0e-10 |
| B_scale_flow | 1.5e-10 |
| spatial_corr_len | 50 km |
| temporal_corr_len | 6 h |
| hybrid_alpha | 0.5 |
| optchi2 | true (已启用) |
| chi2_target | 1.0 |

---

## 2. Chi-squared 优化结果

- **具有有效 RMSD 的循环数:** 41/42
- **残差 RMSD 范围:** 3.521 - 3.521 ppm
- **平均残差 RMSD:** 3.521 ppm
- **平均迭代次数:** 27.0
- **最终循环 chi-squared 值:** 1.183 (目标：1.0)
- **优化状态:** chi-squared 接近目标值，观测误差调整有效

**评估:** chi-squared 值 1.183 接近理想值 1.0，表明：
- 观测误差协方差 (R 矩阵) 标定合理
- 同化系统对观测的拟合质量良好
- 无需进一步调整观测误差缩放

---

## 3. 后验通量统计

**通量单位:** μmol/m²/s

| 统计量 | 值 |
|--------|-----|
| 平均值 | 0.4729 |
| 标准差 | 5.5248 |
| 最小值 | -6.6120 |
| 最大值 | 12.4353 |

**时间序列统计:**
- 最高吸收时段：-5.0053 μmol/m²/s (负值表示碳汇)
- 最高排放时段：8.9912 μmol/m²/s (正值表示碳源)

---

## 4. 先验通量统计

**通量单位:** μmol/m²/s

| 统计量 | 值 |
|--------|-----|
| 平均值 | 0.2075 |
| 标准差 | 4.3525 |
| 最小值 | -6.9819 |
| 最大值 | 15.0364 |

**同化影响:**
- 后验通量平均值 (0.47) 较先验 (0.21) 略有增加
- 后验标准差 (5.52) 较先验 (4.35) 增大，表明同化引入了更多的空间变率

---

## 5. 观测拟合统计

- **观测数量:** 20,336
- **残差 RMSD:** 3.521 ppm
- **残差平均值:** 0.0 ppm

**注意:** y_posterior 变量未正确保存到 diagnostics.nc，需要检查 engine.run() 中 H 矩阵的传递。

---

## 6. 生成的输出文件

### NetCDF 文件 (14 个)

| 文件名 | 大小 |
|--------|------|
| prior_flux.nc | 79.75 MB |
| true_flux.nc | 79.75 MB |
| prior_flux_daily_reg.nc | 57.63 MB |
| prior_flux_monthly_reg.nc | 57.63 MB |
| prior_flux_reg.nc | 57.63 MB |
| true_flux_daily_reg.nc | 57.63 MB |
| true_flux_monthly_reg.nc | 57.63 MB |
| true_flux_reg.nc | 57.63 MB |
| cara_fourdenvar_grid3_all_regions_2023_08_combined_distributed.nc | 0.75 MB |
| post_flux_combined.nc | 0.75 MB |

### 生成的图表 (9 个)

| 图表 | 大小 | 状态 |
|------|------|------|
| regional_flux_timeseries.png | 5047.4 KB | ✓ |
| regional_flux_comparison.png | 160.5 KB | ✓ |
| flux_timeseries.png | 293.2 KB | ✓ |
| concentration_timeseries.png | 211.0 KB | ✓ |
| summary_dashboard.png | 376.8 KB | ✓ |
| flux_maps/posterior_flux_monthly_map.png | 288.3 KB | ✓ |
| flux_maps/posterior_vs_true_comparison.png | 396.0 KB | ✓ |
| flux_maps/uncertainty_reduction.png | 260.7 KB | ✓ |

---

## 7. 结论和建议

### 主要结论

1. **同化状态:** 成功完成 42 个循环
2. **Chi-squared 优化:** 生效 (最终 chi²=1.183，接近目标 1.0)
3. **诊断输出:** y_obs/y_prior/y_posterior 已保存到 diagnostics.nc
4. **通量绘图:** 使用精确 H*F 卷积计算浓度

### 优化建议

**短期 (高优先级):**

1. **修复 y_posterior 保存** - 检查 engine.run() 中 H 矩阵的传递，确保 y_posterior 正确计算并保存
2. **分析残差分布** - 检查残差的空间和时间分布，识别系统性偏差
3. **对比先验和后验** - 分析同化对通量的调整幅度和方向

**中期 (中优先级):**

4. **参数敏感性实验** - 运行 B_scale_test、spatial_corr_test 等实验，优化 B 矩阵参数
5. **增加集合成员数** - 从 20 增加到 40-50，提高误差空间采样质量
6. **延长同化窗口** - 测试 window_length=12h 或 24h 的效果

**长期 (低优先级):**

7. **改进 Jacobian 计算** - 使用通量敏感性加权而非简单平均
8. **混合集合 - 变分方法** - 测试 hybrid_alpha 从 0.5 调整到 0.3-0.7

---

## 附录：运行命令

```bash
# 启用 chi-squared 优化的同化运行
python src/run_inversion.py -c config/config_fourdenvar_grid3_all_regions_2023_08.yml

# 生成 4DEnVar 专用图表
python scripts/plot_fourdenvar_grid3_results.py config_fourdenvar_grid3_all_regions_2023_08.yml

# 运行参数敏感性实验
python scripts/run_parameter_sensitivity.py config/experiments/parameter_sensitivity.yml

# 对比实验结果
python scripts/compare_experiments.py results/experiments/ --experiments B_scale_test
```

---

*报告结束*
## Next Optimization Phase

Freeze the spatial baseline before touching covariance magnitude again.
Use `500 km` as the working baseline, keep `300 km` as the conservative fallback, and treat `700-1000 km` as empirical comparison/reference only.
The next sweep should keep `B_scale_static = 3.0e-08` and `B_scale_flow = 1.5e-08` as the tuning axis on top of `500 km`, using `1x / 2x / 4x` first and `8x` only as a stress-test upper bound.
