# 4DEnVar 使用手册

本文档说明 CARBON-NZ 中 4DEnVar 同化流程的推荐使用方式。当前推荐把“区域图合并 / adaptive region map 生成”作为正式同化前处理步骤，而不是 OSSE 专用分析步骤。

## 1. 总体流程

推荐的 4DEnVar 工作流如下：

```text
1. 准备基础输入
2. 构建或检查 footprint / dilution / Jacobian 输入
3. 生成区域划分指标表
4. 生成 adaptive region_map
5. 更新 4DEnVar 配置
6. 运行 4DEnVar cycling assimilation
7. 合并 posterior、后处理和绘图
8. 做同化诊断与质量控制
```

其中第 3-4 步是新的前处理环节。它的目标不是删除低敏感区域，而是生成“全覆盖、可优化”的区域状态空间：

```text
高信息区域：保持较细 region
低信息区域：合并成 coarse region
所有区域：都进入状态向量并可被同化调整
```

这和之前的 `active20` 诊断实验不同。`active20` 会把未选区域固定为 prior；adaptive region map 不冻结任何 prior-coverage 区域。

## 2. 基础输入要求

一次 4DEnVar 运行至少需要以下输入：

```text
input_dir/grid/<grid_file>
input_dir/grid/<region_map_file>
input_dir/priors/.../<prior_flux>
Jacobian 或 hourly native response 所需输入
观测文件或 synthetic observation 文件
config/experiments/<config>.yml
```

当前 grid3 prior coverage 推荐基线配置为：

```text
config/experiments/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_physB_s050_bscale_x200_b4_priorcov_redesigned_osse.yml
```

核心设置：

```yaml
assimilation_method: fourdenvar
use_cycling: true
use_regional_aggregation: true
flux_aggregation_method: sum
jacobian_aggregation_method: sum

B_spatial_corr: true
B_spatial_corr_len: 50.0
B_scale_static: 2.4e-07
B_scale_flow: 1.2e-07
B_temporal_corr_len: 6.0

flux_scale: 0.5
window_length: 8
cycle_interval: 6
```

## 3. 区域图合并前处理

### 3.1 设计原则

区域图合并的默认目标是服务真实同化，而不是只服务 OSSE。默认模式只能使用真实同化中可获得的信息：

```text
footprint / dilution / Jacobian sensitivity
prior flux magnitude
prior flux temporal variability
prior uncertainty 或 ensemble spread
station/month coverage
grid geometry
```

OSSE 中才有的 `true_flux`、`true-prior gap` 只能用于评估，不应作为真实同化默认区域划分依据。

### 3.2 区域指标表格式

`scripts/build_adaptive_region_map.py` 的第一版从 CSV 指标表生成 adaptive region map。CSV 至少需要 `native_region`，其它列作为评分指标输入。

示例：

```csv
native_region,sensitivity,prior_flux,prior_variability,prior_uncertainty,coverage
0,12.3,0.8,0.15,0.20,1.0
1,9.4,0.5,0.08,0.10,0.7
2,1.2,0.1,0.02,0.05,0.2
```

当前默认权重为：

```yaml
sensitivity: 0.45
prior_flux: 0.25
prior_variability: 0.15
prior_uncertainty: 0.10
coverage: 0.05
```

如果某些列不存在，工具会只使用可用指标，并把有效权重重新归一化。

### 3.3 生成 adaptive region map

推荐先生成一个 `fine20 + coarse8` 的候选区域图：

```powershell
python scripts/build_adaptive_region_map.py `
  --config config/experiments/<base_config>.yml `
  --metrics results/region_design/<tag>_metrics.csv `
  --tag grid3_adaptive_f20_c8 `
  --fine-regions 20 `
  --coarse-regions 8 `
  --mode assimilation
```

输出：

```text
input_dir/grid/region_map_grid3_adaptive_grid3_adaptive_f20_c8.json
results/region_design/grid3_adaptive_f20_c8/region_scores.csv
results/region_design/grid3_adaptive_f20_c8/region_groups.csv
results/region_design/grid3_adaptive_f20_c8/region_design_summary.json
```

`region_map` 使用现有 custom region-map 格式：

```json
{
  "n_regions": 28,
  "index_space": "native_region",
  "source_grid_file": "grid3_prior_coverage.nc",
  "native_regions": [0, 1, 2, 3],
  "region_map": {
    "0": [3],
    "1": [7],
    "20": [13, 14, 15, 16, 17]
  }
}
```

其中 coarse region 也是状态变量，会被同化调整。

### 3.4 OSSE 评估模式

如果只是评估某个 region map 在 OSSE 中的表现，可以显式使用 `osse-eval`：

```powershell
python scripts/build_adaptive_region_map.py `
  --config config/experiments/<base_config>.yml `
  --metrics results/region_design/<tag>_metrics.csv `
  --tag grid3_adaptive_f20_c8_osse_eval `
  --fine-regions 20 `
  --coarse-regions 8 `
  --mode osse-eval `
  --true-flux-path E:/CARBON-NZ/input_dir/priors/priors/land/Biome_CenW/true_flux_osse_v2.nc
```

注意：`--true-flux-path` 只允许在 `osse-eval` 模式使用。真实同化默认模式 `assimilation` 会拒绝该输入。

## 4. 更新 4DEnVar 配置

生成新的 region map 后，需要在 4DEnVar 配置中更新：

```yaml
use_regional_aggregation: true
n_regions: 28
region_map_file: input_dir/grid/region_map_grid3_adaptive_grid3_adaptive_f20_c8.json
```

如果使用 adaptive 全覆盖 region map，不应启用 active-only 逻辑，也不需要把未选区域从状态空间扣除：

```yaml
subtract_inactive_background: false  # 或直接不设置
```

对于真实同化，推荐保留当前较稳健的 B 设置作为起点：

```yaml
B_spatial_corr_len: 50.0
B_scale_static: 2.4e-07
B_scale_flow: 1.2e-07
B_temporal_corr_len: 6.0
```

## 5. 运行 4DEnVar

使用 `src/run_inversion.py` 运行：

```powershell
python src/run_inversion.py `
  --conf config/experiments/<config>.yml `
  --method fourdenvar
```

运行时主流程会：

```text
1. 读取 config
2. configure(year, month, config)
3. 调用 fourdenvar.cycling_fourdenvar.cycling_fourdenvar
4. 合并并分配 posterior
5. post_process
6. 生成通用 plots 和 4DEnVar-specific plots
```

输出目录通常为：

```text
<output_dir>/<config.name>/
```

例如：

```text
E:/CARBON-NZ/results/cara_fourdenvar_..._2023_08/
```

## 6. 推荐诊断

### 6.1 Cycle-level alignment

OSSE 测试建议运行：

```powershell
python scripts/analyze_redesigned_osse_cycle_alignment.py `
  --config config/experiments/<config>.yml `
  --result-dir E:/CARBON-NZ/results/<run_name> `
  --output-json results/cycle_alignment_<tag>.json
```

重点看：

```text
obs_post_rmse
obs_rmse_improvement
flux_cosine
flux_sign_match_fraction
n_obs_improved_flux_negative
```

### 6.2 绘图

可用绘图入口：

```powershell
python scripts/plot_fourdenvar_grid3_results.py config/experiments/<config>.yml
```

主运行链 `src/run_inversion.py` 也会调用新的 plotting 模块生成通用图和 4DEnVar 特定图。

## 7. 当前推荐基线

截至 2026-05-06，当前推荐以以下组合作为后续实验基线：

```text
B structure: physical centroid B
B_spatial_corr_len: 50 km
B_scale: 2x
observation path: hourly native response
region strategy: full-coverage adaptive region map
```

已有 full-state `s050 + B-scale 2x` 参考结果：

```text
post RMSE = 0.06186
mean obs RMSE improvement = 5.382
flux cosine = 0.1645
sign match = 0.5227
bad cycles = 0
```

已有 `active20` 诊断结果：

```text
post RMSE = 0.06217
mean obs RMSE improvement = 5.404
flux cosine = 0.2030
sign match = 0.5789
bad cycles = 0
```

但 `active20` 不是推荐主线，因为它会冻结未进入状态空间的区域。推荐后续用 adaptive full-coverage region map 继承其“降低低信息自由度”的优点，同时避免冻结区域。

## 8. 常见问题

### coarse region 会不会不被调整？

会被调整。coarse region 是状态变量，只是内部多个 native regions 共享一个调整自由度。

```text
state region 20 = native regions [13, 14, 15, 16, 17]
```

同化会优化 `state region 20` 的通量调整量，然后按区域展开规则分配回 native/grid 空间。

### adaptive region map 是否可以跨月份使用？

可以，但指标表应尽量使用多月份、多站点覆盖信息。单月指标生成的 region map 适合快速诊断，不应直接视为长期最优。

### true flux 能不能参与区域划分？

真实同化不能使用 true flux。OSSE 中可以用 true flux 做评估，但默认 `assimilation` 模式不允许 `true_flux_path`。

### 为什么不继续使用 500 km B？

500 km 空间相关长度对当前区域缺乏足够物理支撑。当前测试显示 50 km 在浓度 RMSE 上更稳，并且更符合物理可解释性优先原则。

## 9. 推荐执行顺序

一次新实验建议按下面顺序执行：

```text
1. 准备或更新 metric CSV
2. 运行 build_adaptive_region_map.py 生成 region_map
3. 复制一个基线 config，更新 n_regions 和 region_map_file
4. 运行 src/run_inversion.py --method fourdenvar
5. 检查 cycle outputs 和 combined posterior
6. 运行 plotting
7. 运行 cycle alignment 或其它诊断
8. 决定是否调整 fine/coarse 数量或 B scale
```
