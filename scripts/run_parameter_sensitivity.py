#!/usr/bin/env python
"""
Parameter Sensitivity Experiment Runner

Usage:
    python scripts/run_parameter_sensitivity.py config/experiments/parameter_sensitivity.yml
"""

import yaml
import subprocess
import os
import sys
from itertools import product
from datetime import datetime


def load_experiment_config(config_path):
    """Load experiment configuration from YAML file."""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def run_experiment(base_config, exp_name, params, output_dir):
    """Run a single experiment with given parameters.

    Args:
        base_config: Base configuration file name
        exp_name: Experiment series name
        params: Dictionary of parameters to set
        output_dir: Output directory for results
    """
    # Create experiment name from parameters
    param_str = '_'.join([f'{k}{v}' for k, v in params.items()])
    full_exp_name = f"{exp_name}_{param_str}"

    # Build command
    cmd = [
        'python', 'src/run_inversion.py',
        '-c', f'config/{base_config}',
    ]

    # Note: run_inversion.py doesn't support --set flag directly
    # User needs to modify config files or use environment variables
    print(f"\n{'='*60}")
    print(f"Experiment: {full_exp_name}")
    print(f"Parameters: {params}")
    print(f"{'='*60}")

    # For now, just print the command that would be run
    # In a full implementation, this would modify config or use a wrapper
    print(f"Would run: python src/run_inversion.py -c config/{base_config}")
    print(f"With parameters overridden: {params}")

    # Uncomment below to actually run:
    # subprocess.run(cmd)


def main():
    if len(sys.argv) < 2:
        print("Usage: python run_parameter_sensitivity.py <experiment_config>")
        sys.exit(1)

    exp_config = load_experiment_config(sys.argv[1])
    base_config = exp_config['base_config']
    output_dir = exp_config.get('output_dir', 'results/experiments/')

    os.makedirs(output_dir, exist_ok=True)

    print(f"Base config: {base_config}")
    print(f"Output dir: {output_dir}")
    print(f"Number of experiments: {len(exp_config['experiments'])}")

    for experiment in exp_config['experiments']:
        exp_name = experiment['name']
        params = experiment['params']

        # Generate all parameter combinations
        param_names = list(params.keys())
        param_values = list(params.values())

        print(f"\n>>> Running experiment series: {exp_name}")
        print(f"    Parameters: {param_names}")

        for combo in product(*param_values):
            combo_dict = dict(zip(param_names, combo))
            run_experiment(base_config, exp_name, combo_dict, output_dir)


if __name__ == '__main__':
    main()
