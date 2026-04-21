"""
绘图管理器模块

管理图形保存、命名和版本控制
"""

import os
import logging
from datetime import datetime
from typing import Optional

logger = logging.getLogger(__name__)


class PlotManager:
    """
    绘图管理器

    功能:
    - 统一管理图形保存路径
    - 自动创建输出目录
    - 支持图形版本控制
    """

    def __init__(self,
                 output_dir: str,
                 run_name: str,
                 overwrite: bool = True):
        """
        Args:
            output_dir: 输出目录
            run_name: 运行名称
            overwrite: 是否覆盖已存在的文件
        """
        self.output_dir = output_dir
        self.run_name = run_name
        self.overwrite = overwrite
        self._ensure_directory()

    def _ensure_directory(self):
        """确保输出目录存在"""
        os.makedirs(self.output_dir, exist_ok=True)
        logger.info(f"绘图输出目录：{self.output_dir}")

    def save_figure(self, fig, filename: str, dpi: int = 300):
        """
        保存图形

        Args:
            fig: matplotlib Figure 对象
            filename: 文件名
            dpi: 分辨率
        """
        import matplotlib.pyplot as plt

        filepath = os.path.join(self.output_dir, filename)

        if os.path.exists(filepath) and not self.overwrite:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            name, ext = os.path.splitext(filename)
            filepath = os.path.join(self.output_dir, f"{name}_{timestamp}{ext}")
            logger.info(f"文件已存在，保存为新版本：{filepath}")

        fig.savefig(filepath, dpi=dpi, bbox_inches='tight')
        logger.info(f"图形已保存：{filepath}")

        if not self.overwrite:
            plt.close(fig)
