#!/usr/bin/env python
"""
Experiment Comparison Script

Usage:
    python scripts/compare_experiments.py results/experiments/ --experiments B_scale_test
"""

import argparse
import xarray as xr
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt


def load_experiment_results(experiment_dir):
    """Load experiment results from diagnostics files.

    Args:
        experiment_dir: Directory containing experiment cycle results

    Returns:
        results: Dictionary of cycle results with metrics
    """
    results = {}

    for cycle_dir in sorted(os.listdir(experiment_dir)):
        if cycle_dir.startswith('cycle_'):
            diag_path = os.path.join(experiment_dir, cycle_dir, 'diagnostics.nc')
            if os.path.exists(diag_path):
                diag = xr.open_dataset(diag_path)
                results[cycle_dir] = {
                    'n_iterations': int(diag['n_iterations'].values),
                    'J_prior': float(diag['J_prior'].values) if 'J_prior' in diag else np.nan,
                    'J_posterior': float(diag['J_posterior'].values) if 'J_posterior' in diag else np.nan,
                }

                # Add observation fit metrics if available
                if 'residual_rmsd' in diag.data_vars:
                    results[cycle_dir]['residual_rmsd'] = float(diag['residual_rmsd'].values)
                if 'correlation_coefficient' in diag.data_vars:
                    results[cycle_dir]['correlation'] = float(diag['correlation_coefficient'].values)

    return results


def compare_experiments(results_dict):
    """Compare multiple experiment results.

    Args:
        results_dict: Dictionary of experiment results

    Returns:
        df: DataFrame with comparison data
    """
    df = pd.DataFrame(results_dict).T

    # Calculate J reduction
    if 'J_prior' in df.columns and 'J_posterior' in df.columns:
        df['J_reduction_pct'] = (df['J_prior'] - df['J_posterior']) / df['J_prior'] * 100

    print("\nExperiment Results Comparison:")
    print("="*80)

    columns_to_show = ['n_iterations']
    if 'residual_rmsd' in df.columns:
        columns_to_show.append('residual_rmsd')
    if 'correlation' in df.columns:
        columns_to_show.append('correlation')
    if 'J_reduction_pct' in df.columns:
        columns_to_show.append('J_reduction_pct')

    print(f"{'Cycle':<12} " + " ".join([f"{col:<15}" for col in columns_to_show]))
    print("="*80)

    for cycle_name, row in df.iterrows():
        values = " ".join([f"{row[col]:<15.4f}" if pd.notna(row[col]) else "N/A" for col in columns_to_show])
        print(f"{cycle_name:<12} {values}")

    return df


def plot_comparison(df, output_path, exp_name):
    """Plot comparison chart.

    Args:
        df: DataFrame with comparison data
        output_path: Path to save the plot
        exp_name: Experiment name for title
    """
    n_plots = min(3, len([c for c in df.columns if c != 'n_iterations']))
    if n_plots == 0:
        print("No data to plot")
        return

    fig, axes = plt.subplots(1, n_plots, figsize=(5*n_plots, 4))
    if n_plots == 1:
        axes = [axes]

    plot_cols = [c for c in df.columns if c not in ['n_iterations']][:n_plots]

    for ax, col in zip(axes, plot_cols):
        ax.bar(range(len(df)), df[col])
        ax.set_ylabel(col)
        ax.set_xticks(range(len(df)))
        ax.set_xticklabels(df.index, rotation=45, ha='right')
        ax.grid(True, alpha=0.3)

    plt.suptitle(f'Experiment: {exp_name}')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved comparison plot: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Compare 4DEnVar experiments')
    parser.add_argument('base_dir', help='Base directory for experiments')
    parser.add_argument('--experiments', nargs='+', help='Experiment names to compare')
    parser.add_argument('--output', default='experiment_comparison.png', help='Output plot path')

    args = parser.parse_args()

    for exp_name in args.experiments:
        exp_dir = os.path.join(args.base_dir, exp_name)
        if os.path.exists(exp_dir):
            print(f"\nLoading results for {exp_name}...")
            results = load_experiment_results(exp_dir)

            if results:
                df = compare_experiments(results)
                plot_output = f"{args.output.replace('.png', '')}_{exp_name}.png"
                plot_comparison(df, plot_output, exp_name)
            else:
                print(f"No results found for {exp_name}")
        else:
            print(f"Directory not found: {exp_dir}")


if __name__ == '__main__':
    main()
