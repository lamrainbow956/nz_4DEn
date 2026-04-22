# FourDEnVar Prior-Flux Semantics And Observation Plotting Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make FourDEnVar cycling outputs scientifically unambiguous by saving the scaled assimilation prior, then extend post-process and plotting so `center60 s500_b4 priorcov` can automatically produce `HXW + YC` true/prior/posterior concentration timeseries and monthly uncertainty-reduction maps.

**Architecture:** Keep the fix inside the formal `cycling_fourdenvar -> post_process -> plotting` chain. First lock the saved `prior_flux.nc` semantics with focused tests, then add post-process helpers that derive observation-space and uncertainty products from run outputs, and finally extend common plotting to consume those products with safe skip behavior.

**Tech Stack:** Python, `xarray`, `numpy`, matplotlib/seaborn, existing FourDEnVar cycling code, existing `post_process` and modular plotting test suites.

---

### Task 1: Lock Saved Prior-Flux Semantics

**Files:**
- Modify: `src/tests/test_fourdenvar_output_semantics.py`
- Modify: `src/fourdenvar/cycling_fourdenvar.py`

- [ ] **Step 1: Add a failing test that the saved prior is the scaled assimilation prior**

```python
def test_saved_prior_flux_uses_assimilation_scale_not_source_prior():
    root = _make_temp_dir()
    try:
        prior_path = root / "prior_input.nc"
        true_path = root / "true_input.nc"
        xr.Dataset({"NEE": (["time", "grid"], np.array([[4.0, 8.0]]))}).to_netcdf(prior_path)
        xr.Dataset({"NEE": (["time", "grid"], np.array([[8.0, 16.0]]))}).to_netcdf(true_path)

        save_prior_flux_for_post_process(
            {
                "prior_flux": str(prior_path),
                "true_flux_path": str(true_path),
                "flux_scale": 0.5,
                "biosynthType": "Biome_CenW",
                "jacobian_file": "jacobian_test.nc",
                "use_regional_aggregation": True,
                "window_length": 8,
                "cycle_interval": 6,
            },
            str(root),
        )

        written_prior = xr.open_dataset(root / "prior_flux.nc")
        np.testing.assert_allclose(written_prior["NEE"].values, np.array([[2.0, 4.0]]))
        assert written_prior.attrs["source_role"] == "assimilation_prior"
        assert written_prior.attrs["flux_scale"] == 0.5
    finally:
        shutil.rmtree(root, ignore_errors=True)
```

- [ ] **Step 2: Run the focused semantics test and confirm the failure mode**

Run: `python -m pytest src/tests/test_fourdenvar_output_semantics.py::test_saved_prior_flux_uses_assimilation_scale_not_source_prior -q`

Expected: `FAIL` because the saved `prior_flux.nc` still reflects the unscaled source file or otherwise does not match the actual assimilation prior semantics.

- [ ] **Step 3: Update the prior-saving helper to persist the scaled prior as the run output**

```python
def save_prior_flux_for_post_process(config: Dict, output_dir: str) -> None:
    prior_flux_path = config.get("prior_flux")
    true_flux_path = config.get("true_flux_path")
    flux_scale = float(config.get("flux_scale", 1.0))

    if os.path.exists(prior_flux_path):
        prior_ds = xr.open_dataset(prior_flux_path).copy()
        if "NEE" in prior_ds.data_vars:
            prior_ds["NEE"] = prior_ds["NEE"] * flux_scale
        prior_ds.attrs["flux_scale"] = flux_scale
        prior_ds.attrs["source_role"] = "assimilation_prior"
        prior_ds.to_netcdf(os.path.join(output_dir, "prior_flux.nc"))

    if config.get("biosynthType", "None") != "None" and true_flux_path and os.path.exists(true_flux_path):
        true_ds = xr.open_dataset(true_flux_path).copy()
        true_ds.attrs["flux_scale"] = 1.0
        true_ds.attrs["source_role"] = "true_flux"
        true_ds.to_netcdf(os.path.join(output_dir, "true_flux.nc"))
```

- [ ] **Step 4: Re-run the full output-semantics test file**

Run: `python -m pytest src/tests/test_fourdenvar_output_semantics.py -q`

Expected: all tests in the file pass, including the new scaled-prior assertion and the existing unscaled-true assertion.

- [ ] **Step 5: Commit the semantics fix**

```bash
git add src/tests/test_fourdenvar_output_semantics.py src/fourdenvar/cycling_fourdenvar.py
git commit -m "fix: save scaled assimilation prior for fourdenvar outputs"
```

### Task 2: Build Observation-Space And Uncertainty Post-Process Products

**Files:**
- Modify: `src/tests/test_post_process_regional_lat_lon.py`
- Modify: `src/post_process.py`
- Check reference: `src/data/obs_preprocessor.py`
- Check reference: `src/util_funcs.py`

- [ ] **Step 1: Add a failing post-process test for true/prior/post simulated observation products**

```python
def test_post_process_derives_true_prior_post_observation_products_for_cycling():
    tmp_root = Path.cwd() / "_codex_obs_products_runtime"
    if tmp_root.exists():
        shutil.rmtree(tmp_root, ignore_errors=True)
    tmp_root.mkdir(parents=True, exist_ok=True)

    try:
        input_dir = tmp_root / "input"
        output_dir = tmp_root / "results"
        run_dir = output_dir / "test_run"
        (input_dir / "grid").mkdir(parents=True, exist_ok=True)
        (input_dir / "observations").mkdir(parents=True, exist_ok=True)
        run_dir.mkdir(parents=True, exist_ok=True)

        xr.Dataset({"land": (["lat", "lon"], np.ones((2, 2)))}, coords={"lat": [0.0, 1.0], "lon": [10.0, 11.0]}).to_netcdf(input_dir / "grid" / "grid.nc")
        xr.Dataset({"H": (["obs_time", "station", "time", "grid"], np.ones((2, 2, 1, 4)))}, coords={"obs_time": [0, 1], "station": ["HXW", "YC"], "time": [0], "grid": [0, 1, 2, 3]}).to_netcdf(input_dir / "jacobian_test.nc")
        xr.Dataset({"dat_X": (["station", "obs_time"], np.zeros((2, 2)))}, coords={"station": ["HXW", "YC"], "obs_time": np.array(["2023-08-01T00:00:00", "2023-08-01T03:00:00"], dtype="datetime64[ns]")}).to_netcdf(input_dir / "observations" / "observations.nc")

        xr.Dataset({"NEE": (["time", "grid"], np.ones((2, 4)))}).to_netcdf(run_dir / "true_flux.nc")
        xr.Dataset({"NEE": (["time", "grid"], np.ones((2, 4)) * 0.5)}).to_netcdf(run_dir / "prior_flux.nc")
        xr.Dataset({"NEE": (["time", "grid"], np.ones((2, 4)) * 0.75)}).to_netcdf(run_dir / "post_flux_combined.nc")

        config = {
            "input_dir": str(input_dir) + os.sep,
            "output_dir": str(output_dir) + os.sep,
            "name": "test_run",
            "jacobian_file": "jacobian_test.nc",
            "biosynthType": "Biome_CenW",
            "use_cycling": True,
            "use_regional_aggregation": False,
            "grid_file": "grid.nc",
            "prior_flux_grid_file": "grid.nc",
            "stations": ["HXW", "YC"],
        }

        post_process(2023, 8, config)

        assert (run_dir / "true_observations.nc").exists()
        assert (run_dir / "prior_observations.nc").exists()
        assert (run_dir / "post_observations.nc").exists()
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
```

- [ ] **Step 2: Add a failing post-process test for monthly uncertainty sd products**

```python
def test_post_process_derives_monthly_uncertainty_sd_lat_lon_products_when_covariances_exist():
    tmp_root = Path.cwd() / "_codex_unc_products_runtime"
    if tmp_root.exists():
        shutil.rmtree(tmp_root, ignore_errors=True)
    tmp_root.mkdir(parents=True, exist_ok=True)

    try:
        input_dir = tmp_root / "input"
        output_dir = tmp_root / "results"
        run_dir = output_dir / "test_run"
        (input_dir / "grid").mkdir(parents=True, exist_ok=True)
        run_dir.mkdir(parents=True, exist_ok=True)

        xr.Dataset(
            {
                "land": (["lat", "lon"], np.array([[1, 1], [1, 1]], dtype=float)),
                "grididx": (["lat", "lon"], np.array([[0, 1], [2, 3]], dtype=float)),
            },
            coords={"lat": [0.0, 1.0], "lon": [10.0, 11.0]},
        ).to_netcdf(input_dir / "grid" / "grid.nc")

        xr.Dataset({"NEE": (["time", "grid"], np.ones((1, 4)))}, coords={"time": np.array(["2023-08-01T00:00:00"], dtype="datetime64[ns]"), "grid": np.arange(4)}).to_netcdf(run_dir / "prior_flux.nc")
        xr.Dataset({"NEE": (["time", "grid"], np.ones((1, 4)))}, coords={"time": np.array(["2023-08-01T00:00:00"], dtype="datetime64[ns]"), "grid": np.arange(4)}).to_netcdf(run_dir / "post_flux_combined.nc")
        xr.Dataset({"B": (["time", "grid_1", "grid_2"], np.array([np.eye(4)]))}, coords={"time": np.array(["2023-08-01T00:00:00"], dtype="datetime64[ns]"), "grid_1": np.arange(4), "grid_2": np.arange(4)}).to_netcdf(run_dir / "prior_error_cov_daily.nc")
        xr.Dataset({"B": (["grid_1", "grid_2"], np.eye(4))}, coords={"grid_1": np.arange(4), "grid_2": np.arange(4)}).to_netcdf(run_dir / "prior_error_cov_monthly.nc")
        xr.Dataset({"A": (["time", "grid_1", "grid_2"], np.array([np.eye(4) * 0.25]))}, coords={"time": np.array(["2023-08-01T00:00:00"], dtype="datetime64[ns]"), "grid_1": np.arange(4), "grid_2": np.arange(4)}).to_netcdf(run_dir / "post_error_cov_daily.nc")
        xr.Dataset({"A": (["grid_1", "grid_2"], np.eye(4) * 0.25)}, coords={"grid_1": np.arange(4), "grid_2": np.arange(4)}).to_netcdf(run_dir / "post_error_cov_monthly.nc")

        config = {
            "input_dir": str(input_dir) + os.sep,
            "output_dir": str(output_dir) + os.sep,
            "name": "test_run",
            "biosynthType": "None",
            "use_cycling": True,
            "use_regional_aggregation": False,
            "grid_file": "grid.nc",
            "prior_flux_grid_file": "grid.nc",
        }

        post_process(2023, 8, config)

        assert (run_dir / "prior_error_sd_monthly_lat_lon.nc").exists()
        assert (run_dir / "post_error_sd_monthly_lat_lon.nc").exists()
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
```

- [ ] **Step 3: Run the two new post-process tests and confirm they fail for missing products**

Run: `python -m pytest src/tests/test_post_process_regional_lat_lon.py -k "observation_products or uncertainty_sd" -q`

Expected: `FAIL` because the current post-process flow does not yet emit observation-space products or lat/lon sd products for this cycling path.

- [ ] **Step 4: Add a helper that projects saved flux products into observation space**

```python
def _save_observation_space_products(config):
    H_full, _, _ = load_all_observations(config)
    obs_ds = ObsPreprocessor(config).load_observations()
    station_coords = obs_ds["station"].values
    obs_time_coords = obs_ds["obs_time"].values

    def _save_obs_product(filename_in, filename_out):
        flux_ds = xr.open_dataset(run_output_path(config, filename_in))
        flux = flux_ds["NEE"].values
        modeled = H_full.reshape(len(obs_time_coords), len(station_coords), -1).reshape(len(obs_time_coords) * len(station_coords), -1).dot(flux.reshape(flux.shape[0], -1).mean(axis=0))
        modeled = modeled.reshape(len(obs_time_coords), len(station_coords)).T
        xr.Dataset(
            {"dat_X": (["station", "obs_time"], modeled)},
            coords={"station": station_coords, "obs_time": obs_time_coords},
        ).to_netcdf(run_output_path(config, filename_out))
```

- [ ] **Step 5: Add a helper that emits sd products only when covariance inputs exist**

```python
def _maybe_save_uncertainty_products(config, grid):
    required = [
        run_output_path(config, "prior_error_cov_daily.nc"),
        run_output_path(config, "prior_error_cov_monthly.nc"),
        run_output_path(config, "post_error_cov_daily.nc"),
        run_output_path(config, "post_error_cov_monthly.nc"),
    ]
    if not all(os.path.exists(path) for path in required):
        print("  Skipping uncertainty products (covariance outputs unavailable)")
        return

    calc_flux_sd(config)
    flux_sd_to_lat_lon(config, grid)
```

- [ ] **Step 6: Wire both helpers into `post_process` after flux products are available**

```python
grid = xr.open_dataset(config["input_dir"] + f"grid/{grid_file}")
flux_to_lat_lon(config, grid)
flux_to_reg(config, grid)
_save_observation_space_products(config)
_maybe_save_uncertainty_products(config, grid)
```

- [ ] **Step 7: Re-run the post-process regression file**

Run: `python -m pytest src/tests/test_post_process_regional_lat_lon.py -q`

Expected: the file passes, including the new observation-product and uncertainty-product coverage.

- [ ] **Step 8: Commit the post-process product work**

```bash
git add src/tests/test_post_process_regional_lat_lon.py src/post_process.py
git commit -m "feat: derive fourdenvar observation and uncertainty products"
```

### Task 3: Add HXW+YC Concentration Timeseries And Monthly Uncertainty Plot Coverage

**Files:**
- Modify: `src/tests/test_plotting_timeseries.py`
- Modify: `src/tests/test_plotting_flux_maps.py`
- Modify: `src/plotting/timeseries.py`
- Modify: `src/plotting/flux_maps.py`

- [ ] **Step 1: Add a failing plotting test for the new dual-panel concentration figure**

```python
def test_plot_true_prior_post_concentration_timeseries(mock_config, tmp_path):
    run_dir = Path(mock_config["output_dir"]) / mock_config["name"]
    obs_times = xr.open_dataset(run_dir / "observations.nc")["obs_time"].values
    stations = ["HXW", "YC"]

    for name, scale in [("true_observations.nc", 3.0), ("prior_observations.nc", 1.5), ("post_observations.nc", 2.0)]:
        xr.Dataset(
            {"dat_X": (["station", "obs_time"], np.ones((2, len(obs_times))) * scale)},
            coords={"station": stations, "obs_time": obs_times},
        ).to_netcdf(run_dir / name)

    output_path = tmp_path / "concentration_true_prior_post_timeseries.png"
    plot_true_prior_post_concentration_timeseries(mock_config, output_path=str(output_path))

    assert output_path.exists()
    assert output_path.stat().st_size > 0
```

- [ ] **Step 2: Add a failing plotting test that `plot_all_flux_maps` emits uncertainty reduction when sd products exist**

```python
def test_plot_all_flux_maps_generates_uncertainty_reduction_when_sd_products_exist():
    tmp_root = Path.cwd() / "_codex_plotting_unc_runtime"
    if tmp_root.exists():
        shutil.rmtree(tmp_root, ignore_errors=True)
    tmp_root.mkdir(parents=True, exist_ok=True)

    try:
        output_dir = tmp_root / "results"
        run_dir = output_dir / "test_run_2023_08"
        run_dir.mkdir(parents=True)
        input_dir = tmp_root / "input"
        (input_dir / "grid").mkdir(parents=True)

        xr.Dataset({"land": (["lat", "lon"], np.ones((4, 4)))}, coords={"lat": np.arange(4), "lon": np.arange(4)}).to_netcdf(input_dir / "grid" / "grid.nc")
        xr.Dataset({"NEE": (["lat", "lon"], np.ones((4, 4))) }).to_netcdf(run_dir / "prior_flux_monthly_lat_lon.nc")
        xr.Dataset({"NEE": (["lat", "lon"], np.ones((4, 4)) * 0.8)}).to_netcdf(run_dir / "post_flux_monthly_lat_lon.nc")
        xr.Dataset({"NEE_unc": (["lat", "lon"], np.ones((4, 4)))}).to_netcdf(run_dir / "prior_error_sd_monthly_lat_lon.nc")
        xr.Dataset({"NEE_unc": (["lat", "lon"], np.ones((4, 4)) * 0.5)}).to_netcdf(run_dir / "post_error_sd_monthly_lat_lon.nc")

        config = {"output_dir": str(output_dir), "name": "test_run_2023_08", "input_dir": str(input_dir)}
        plot_all_flux_maps(config)

        expected = run_dir / "plots" / "00_common" / "flux_maps" / "uncertainty_reduction_monthly.png"
        assert expected.exists()
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
```

- [ ] **Step 3: Run the focused plotting tests and confirm they fail first**

Run: `python -m pytest src/tests/test_plotting_timeseries.py src/tests/test_plotting_flux_maps.py -k "true_prior_post or uncertainty_reduction" -q`

Expected: `FAIL` because the new concentration plotting function does not exist yet or the common plotter does not exercise the new path correctly.

- [ ] **Step 4: Implement the new dual-panel concentration plotting function**

```python
def plot_true_prior_post_concentration_timeseries(config, output_path=None):
    true_obs = xr.open_dataset(run_output_path(config, "true_observations.nc"))
    prior_obs = xr.open_dataset(run_output_path(config, "prior_observations.nc"))
    post_obs = xr.open_dataset(run_output_path(config, "post_observations.nc"))

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for ax, station in zip(axes, ["HXW", "YC"]):
        ax.plot(true_obs["obs_time"].data, true_obs["dat_X"].sel(station=station).data, color="k", label="True")
        ax.plot(prior_obs["obs_time"].data, prior_obs["dat_X"].sel(station=station).data, color="r", label="Prior")
        ax.plot(post_obs["obs_time"].data, post_obs["dat_X"].sel(station=station).data, color="b", label="Posterior")
        ax.set_title(station)
        ax.set_ylabel(r"CO$_2$ (ppm)")
        ax.legend(loc="upper right", prop={"size": 6})

    axes[-1].set_xlabel("Time")
    output_path = output_path or ensure_plot_dir(config, "00_common/timeseries/concentration_true_prior_post_timeseries.png")
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight", dpi=600)
    plt.close()
```

- [ ] **Step 5: Wire the new plot into `plot_all_timeseries` with explicit skip behavior**

```python
if have_run_outputs(config, [
    "true_observations.nc",
    "prior_observations.nc",
    "post_observations.nc",
]):
    plot_true_prior_post_concentration_timeseries(config)
else:
    print("  Skipping true/prior/post concentration timeseries (observation products unavailable)")
```

- [ ] **Step 6: Keep the monthly uncertainty map path strict and explicit**

```python
if have_run_outputs(config, [
    "prior_error_sd_monthly_lat_lon.nc",
    "post_error_sd_monthly_lat_lon.nc",
]):
    plot_uncertainty_reduction_monthly(config)
    print("  Generated uncertainty reduction map")
else:
    print("  Skipping uncertainty reduction map (monthly uncertainty outputs unavailable)")
```

- [ ] **Step 7: Re-run the plotting test files**

Run: `python -m pytest src/tests/test_plotting_timeseries.py src/tests/test_plotting_flux_maps.py -q`

Expected: both plotting test files pass, including the new concentration-plot coverage and the uncertainty-reduction path.

- [ ] **Step 8: Commit the plotting additions**

```bash
git add src/tests/test_plotting_timeseries.py src/tests/test_plotting_flux_maps.py src/plotting/timeseries.py src/plotting/flux_maps.py
git commit -m "feat: plot fourdenvar concentration and uncertainty diagnostics"
```

### Task 4: Verify On The Real `center60 s500_b4 priorcov` Run

**Files:**
- Modify: `src/post_process.py` or plotting files only if real-run verification exposes integration bugs
- Check outputs under: `results/cara_fourdenvar_grid3_small_osse_2023_08_tunedb_corr_s500_b4_center60_priorcov_2023_08/`

- [ ] **Step 1: Re-run the focused regression suites before touching the real result**

Run: `python -m pytest src/tests/test_fourdenvar_output_semantics.py src/tests/test_post_process_regional_lat_lon.py src/tests/test_plotting_timeseries.py src/tests/test_plotting_flux_maps.py -q`

Expected: all targeted tests pass.

- [ ] **Step 2: Re-run post-process on the real priorcov result**

Run:

```bash
@'
from pathlib import Path
import yaml
from post_process import post_process

config_path = Path(r'E:/CARBON-NZ/config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov.yml')
config = yaml.safe_load(config_path.read_text(encoding='utf-8'))
post_process(2023, 8, config)
'@ | python -
```

Expected: completes without exception and refreshes run products under `results/cara_fourdenvar_grid3_small_osse_2023_08_tunedb_corr_s500_b4_center60_priorcov_2023_08/`.

- [ ] **Step 3: Re-run common plotting on the same real result**

Run:

```bash
@'
from pathlib import Path
import yaml
from plotting import plot_all_common

config_path = Path(r'E:/CARBON-NZ/config/config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500_b4_priorcov.yml')
config = yaml.safe_load(config_path.read_text(encoding='utf-8'))
plot_all_common(config, 'fourdenvar')
'@ | python -
```

Expected: completes without exception and writes the new figures when products exist.

- [ ] **Step 4: Verify the real run contains the new observation and uncertainty artifacts**

Run:

```bash
@'
from pathlib import Path
base = Path(r'E:/CARBON-NZ/results/cara_fourdenvar_grid3_small_osse_2023_08_tunedb_corr_s500_b4_center60_priorcov_2023_08')
for name in [
    'prior_flux.nc',
    'true_flux.nc',
    'true_observations.nc',
    'prior_observations.nc',
    'post_observations.nc',
    'prior_error_sd_monthly_lat_lon.nc',
    'post_error_sd_monthly_lat_lon.nc',
]:
    print(name, (base / name).exists())
'@ | python -
```

Expected:

- `prior_flux.nc`, `true_flux.nc`, `true_observations.nc`, `prior_observations.nc`, `post_observations.nc` should exist.
- The monthly sd products should exist if covariance products are available for this workflow; otherwise the absence must match the explicit skip path from plotting.

- [ ] **Step 5: Verify the two requested plot outputs**

Run:

```bash
@'
from pathlib import Path
base = Path(r'E:/CARBON-NZ/results/cara_fourdenvar_grid3_small_osse_2023_08_tunedb_corr_s500_b4_center60_priorcov_2023_08/plots/00_common')
for name in [
    base / 'timeseries' / 'concentration_true_prior_post_timeseries.png',
    base / 'flux_maps' / 'uncertainty_reduction_monthly.png',
]:
    print(name.name, name.exists(), name.stat().st_size if name.exists() else 0)
'@ | python -
```

Expected:

- `concentration_true_prior_post_timeseries.png` exists and has nonzero size.
- `uncertainty_reduction_monthly.png` exists with nonzero size when monthly sd products exist; otherwise plotting logs must show the explicit skip reason.

- [ ] **Step 6: Commit any integration fixes required by the real-run verification**

```bash
git add src/fourdenvar/cycling_fourdenvar.py src/post_process.py src/plotting/timeseries.py src/plotting/flux_maps.py src/tests/test_fourdenvar_output_semantics.py src/tests/test_post_process_regional_lat_lon.py src/tests/test_plotting_timeseries.py src/tests/test_plotting_flux_maps.py
git commit -m "fix: finalize fourdenvar prior semantics and diagnostics"
```
