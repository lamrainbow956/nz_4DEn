"""
诊断图模块

生成同化诊断图：收敛历史、不确定性降低等
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Optional


class DiagnosticsPlotter:
    """
    诊断图生成器
    """

    def __init__(self, plot_manager):
        """
        Args:
            plot_manager: PlotManager 实例
        """
        self.plot_manager = plot_manager

    def plot_convergence(self,
                         J_history: np.ndarray,
                         filename: str = 'convergence_history.png'):
        """
        绘制收敛历史

        Args:
            J_history: 代价值历史
            filename: 输出文件名
        """
        fig, ax = plt.subplots(figsize=(10, 6))

        iterations = np.arange(len(J_history))
        ax.semilogy(iterations, J_history, 'b-o', linewidth=2)
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Cost Function J')
        ax.set_title('Convergence History')
        ax.grid(True, alpha=0.3)

        self.plot_manager.save_figure(fig, filename)
        return fig

    def plot_uncertainty_reduction(self,
                                   prior_unc: np.ndarray,
                                   post_unc: np.ndarray,
                                   filename: str = 'uncertainty_reduction.png'):
        """
        绘制不确定性降低

        Args:
            prior_unc: 先验不确定性
            post_unc: 后验不确定性
            filename: 输出文件名
        """
        fig, ax = plt.subplots(figsize=(10, 6))

        # Avoid division by zero
        with np.errstate(divide='ignore', invalid='ignore'):
            reduction = np.where(prior_unc > 0, (1 - post_unc / prior_unc) * 100, 0)

        ax.bar(range(len(reduction)), reduction)
        ax.set_xlabel('Grid Index')
        ax.set_ylabel('Uncertainty Reduction (%)')
        ax.set_title('Posterior Uncertainty Reduction')
        ax.grid(True, alpha=0.3, axis='y')

        self.plot_manager.save_figure(fig, filename)
        return fig

    def plot_flux_comparison(self,
                             prior_flux: np.ndarray,
                             post_flux: np.ndarray,
                             time_idx: int = 0,
                             filename: str = 'flux_comparison.png'):
        """
        绘制通量对比

        Args:
            prior_flux: 先验通量 (n_time, n_grid)
            post_flux: 后验通量
            time_idx: 时间索引
            filename: 输出文件名
        """
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # Reshape for imshow if needed (assume square grid for visualization)
        n_grid = prior_flux.shape[1]
        grid_size = int(np.sqrt(n_grid))

        prior_2d = prior_flux[time_idx, :grid_size*grid_size].reshape(grid_size, grid_size)
        post_2d = post_flux[time_idx, :grid_size*grid_size].reshape(grid_size, grid_size)
        diff = post_2d - prior_2d

        im1 = axes[0].imshow(prior_2d, cmap='RdBu_r')
        axes[0].set_title('Prior Flux')
        plt.colorbar(im1, ax=axes[0])

        im2 = axes[1].imshow(post_2d, cmap='RdBu_r')
        axes[1].set_title('Posterior Flux')
        plt.colorbar(im2, ax=axes[1])

        im3 = axes[2].imshow(diff, cmap='RdBu_r')
        axes[2].set_title('Difference (Post - Prior)')
        plt.colorbar(im3, ax=axes[2])

        plt.tight_layout()
        self.plot_manager.save_figure(fig, filename)
        return fig
