"""
日志配置模块

提供统一的日志配置
"""

import logging
import os
import sys
from logging.handlers import RotatingFileHandler


def setup_logging(log_file: str = None,
                  level: int = logging.INFO,
                  format_str: str = None) -> logging.Logger:
    """
    配置日志系统

    Args:
        log_file: 日志文件路径（可选）
        level: 日志级别
        format_str: 日志格式

    Returns:
        logger: 配置好的 logger
    """
    if format_str is None:
        format_str = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'

    logger = logging.getLogger('fourdenvar')
    logger.setLevel(level)
    logger.handlers.clear()

    # 控制台处理器
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_formatter = logging.Formatter(format_str)
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)

    # 文件处理器（如果指定了文件）
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = RotatingFileHandler(
            log_file,
            maxBytes=10*1024*1024,  # 10 MB
            backupCount=5,
            delay=True,  # Delay opening file until first message
            encoding='utf-8'
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(console_formatter)
        logger.addHandler(file_handler)

    return logger


def cleanup_logging(logger: logging.Logger = None):
    """
    清理日志处理器（释放文件句柄）

    Args:
        logger: 要清理的 logger（如为 None 则清理 'fourdenvar' logger）
    """
    if logger is None:
        logger = logging.getLogger('fourdenvar')

    for handler in logger.handlers[:]:
        handler.close()
        logger.removeHandler(handler)
