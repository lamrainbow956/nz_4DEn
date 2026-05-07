#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
# Run inversion.
#
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

# ---------------------------- Import Packages --------------------------------
# Import python packages
import gc
import multiprocessing
import os
import sys
# Import custom modules
from construct_grid import construct_grid
from construct_jacobian import construct_jacobian
from construct_flux_vec import construct_flux_vec
from construct_obs_vec import construct_obs_vec
from construct_prior_error_cov import construct_prior_error_cov
from construct_obs_error_cov import construct_obs_error_cov
# 保留原有导入用于向后兼容
from bayesinv import bayesinv
from bayesinv_enkf import bayesinv_enkf
from construct_ensemble import construct_ensemble
from post_process import post_process
from plot_output import plot_output
from util_funcs import read_configs, configure, debug
from utils.file_manager import clean_results_directory, ensure_directory_exists
import argparse

# 新增：同化器注册表
from assimilators import create_assimilator, AssimilationConfig
from assimilators.registry import AssimilatorRegistry
# -----------------------------------------------------------------------------

# -----------------------------------------------------------------------------
def build_fourdenvar_combined_output_path(run_output_dir):
    """Return a short combined-product path to avoid Windows NetCDF path limits."""
    return os.path.join(run_output_dir, "combined.nc")


def run_inversion_scipts(year_month, args = None):
    """
    Run inversion scripts in sequence
    """
    year, month, config = year_month
    debug('step 0 config: {}'.format(str(config.keys())))
    config = configure(year, month, config)
    log_dir = config.get('output_dir')
    log_file = None
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    if log_dir:
        ensure_directory_exists(log_dir)
        log_path = os.path.join(log_dir, f"{config['name']}.log")
        log_file = open(log_path, "a", buffering=1)

        # 清理旧结果（排除当前日志文件）
        clean_results_directory(config, exclude_files=[log_path])

        class Tee:
            def __init__(self, *streams):
                self.streams = streams

            def write(self, data):
                for stream in self.streams:
                    stream.write(data)
                    stream.flush()

            def flush(self):
                for stream in self.streams:
                    stream.flush()

        sys.stdout = Tee(sys.stdout, log_file)
        sys.stderr = Tee(sys.stderr, log_file)

    print(f"{year}_{month:02}")
    debug('step 1 config: {}'.format(str(config.keys())))
    try:
        # 确定同化方法（支持新注册表方式和旧配置方式）
        method_name = None

        # 优先级：命令行参数 > config 配置 > 旧配置推断
        if args is not None and getattr(args, 'method', None):
            method_name = args.method
        elif config.get('assimilation_method'):
            method_name = config['assimilation_method']
        else:
            # 向后兼容：从旧配置键推断方法
            use_enkf = config.get('enkf', False) or (args is not None and getattr(args, 'enkf', False))
            use_cycling = config.get('use_cycling', False) or (args is not None and getattr(args, 'cycling', False))
            if use_cycling:
                method_name = 'cycling_enkf'
            elif use_enkf:
                method_name = 'enkf'
            else:
                method_name = 'variational'

        # 4DEnVar 使用独立流程，不通过注册表验证
        if method_name == 'fourdenvar':
            print('#~~~~~~~~~~~~~~~ Running 4DEnVar inversion ~~~~~~~~~~~~~~~#')

            # 设置输出目录
            output_dir = config.get('output_dir', 'results/')
            experiment_name = config.get('name', '4denvar_run')
            run_output_dir = os.path.join(output_dir, experiment_name)
            os.makedirs(run_output_dir, exist_ok=True)

            # 运行 cycling 4DEnVar
            from fourdenvar.cycling_fourdenvar import cycling_fourdenvar, combine_and_distribute_posterior
            cycle_results = cycling_fourdenvar(config, run_output_dir)

            print(f"\nCompleted {len(cycle_results)} cycles.")

            # 合并结果
            skip_first = config.get('skip_first_cycles', 3)
            skip_last = config.get('skip_last_cycles', 3)
            combined_output = build_fourdenvar_combined_output_path(run_output_dir)

            combine_and_distribute_posterior(
                result_dir=run_output_dir,
                output_path=combined_output,
                config=config,
                skip_first_cycles=skip_first,
                skip_last_cycles=skip_last
            )
            print(f"\n4DEnVar processing completed. Combined product: {combined_output}")

            # 后处理和绘图
            post_process(year, month, config)

            # 使用新绘图模块生成通用图和特有诊断图
            from plotting import plot_all_common, plot_method_specific
            plot_all_common(config, method_name)
            plot_method_specific(config, method_name)
        else:
            # 验证配置（非 4DEnVar 方法）
            registry = AssimilatorRegistry.get_instance()
            config_errors = registry.validate_config(method_name, config)
            if config_errors:
                raise ValueError(f"配置验证失败：{', '.join(config_errors)}")

            # 构建 AssimilationConfig
            assim_config = AssimilationConfig(
                window_length=config.get('window_length', 24),
                cycle_interval=config.get('cycle_interval', 6),
                n_members=getattr(args, 'n_members', config.get('n_members', 100)),
                obs_error_scale=getattr(args, 'obs', config.get('obs_error_scale', 0.1)),
                localization_cutoff=config.get('localization_cutoff', 500.0),
                inflation_factor=config.get('inflation_factor', 1.0),
                extra_config=config
            )

            # 通过注册表创建并运行同化器
            assimilator = create_assimilator(method_name, assim_config)
            result = assimilator.run(year, month, assim_config)

            # 处理结果（后处理和绘图）
            post_process(year, month, config)

            # 使用新绘图模块生成通用图和特有诊断图
            from plotting import plot_all_common, plot_method_specific
            plot_all_common(config, method_name)
            plot_method_specific(config, method_name)
        gc.collect()
    finally:
        if log_file:
            sys.stdout = original_stdout
            sys.stderr = original_stderr
            log_file.close()

def initArgs():
    parser = argparse.ArgumentParser(
        description="run inversion",
        epilog="")
    parser.add_argument("-c", "--conf",
            help="config filename",
            default="../config/config.yml")
    parser.add_argument("-e", "--enkf",
            action="store_true",
            help="use Ensemble Kalman Filter (EnKF) instead of variational Bayesian",
            default=False)
    parser.add_argument("-n", "--n-members",
            type=int,
            help="number of ensemble members for EnKF (default: 100)",
            default=100)
    parser.add_argument("-s", "--seed",
            type=int,
            help="random seed for ensemble generation (default: 42)",
            default=42)
    parser.add_argument("--cycling",
            action="store_true",
            help="use cycling EnSRF (sliding window) instead of batch EnSRF",
            default=False)
    parser.add_argument("-f", "--flux",
            type=float,
            help="flux uncertainty",
            default=1)
    parser.add_argument("-o", "--obs",
            type=float,
            help="obs uncertainty",
            default=0.1)
    parser.add_argument("-m", "--method",
            type=str,
            choices=['variational', 'enkf', 'cycling_enkf', 'fourdenvar'],
            help="assimilation method (default: infer from config)",
            default=None)
    return parser.parse_args()

def run_inversion():
    """
    Run inversion
    """
    print('#~~~~~~~~~~~~~~~ Running CarbonWatch-NZ inversion ~~~~~~~~~~~~~~~#')
    args = initArgs()
    print(f"start argments: {args}")
    # Read configuration file
    config = read_configs(args.conf)
    # Configure months to run
    years = range(2023, 2023+1)
    months = range(8, 8+1)
    year_month_combinations = [(year, month, config) for year in years for month in months]
    use_multiprocessing = False
    if use_multiprocessing == True:
        num_processes = 20
        with multiprocessing.Pool(num_processes) as pool:
            pool.map(run_inversion_scipts, year_month_combinations)
    else:
        for year_month in year_month_combinations:
            run_inversion_scipts(year_month, args)
        
if __name__ == "__main__":
    run_inversion()
# -----------------------------------------------------------------------------
