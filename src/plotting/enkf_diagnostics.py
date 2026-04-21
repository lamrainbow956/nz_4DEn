"""
EnKF 批量模式特有诊断图模块
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import os

from .base import ensure_plot_dir


def plot_enkf_specific(config):
    """
    生成所有 EnKF 特有诊断图
    """
    print("Generating EnKF diagnostics...")
    # 根据实际数据文件添加诊断图
    # 当前为占位实现，后续可根据需要添加具体诊断图
    print("  EnKF diagnostics complete.")
