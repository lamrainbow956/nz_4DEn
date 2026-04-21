import os
import shutil
import logging

logger = logging.getLogger(__name__)


def clean_results_directory(config: dict, exclude_files: list = None):
    """
    清空当前配置的输出目录

    Args:
        config: 配置字典，需包含 'output_dir' 和 'name'
        exclude_files: 要排除的文件路径列表（如当前日志文件）

    Raises:
        ValueError: 如果目标目录不在 output_dir 内
        OSError: 如果无权限删除
    """
    output_dir = config.get('output_dir')
    run_name = config.get('name')

    if not output_dir or not run_name:
        logger.warning("output_dir 或 name 未配置，跳过结果目录清理")
        return

    target_dir = os.path.join(output_dir, run_name)
    target_dir_abs = os.path.abspath(target_dir)
    output_dir_abs = os.path.abspath(output_dir)

    if not (target_dir_abs.startswith(output_dir_abs + os.sep) or
            target_dir_abs == output_dir_abs):
        raise ValueError(f"安全错误：目标目录 {target_dir} 不在 output_dir {output_dir} 内")

    if not os.path.exists(target_dir):
        logger.info(f"结果目录不存在，无需清理：{target_dir}")
        return

    if not os.path.isdir(target_dir):
        raise ValueError(f"目标路径不是目录：{target_dir}")

    if exclude_files is None:
        exclude_files = []
    exclude_files_abs = [os.path.abspath(f) for f in exclude_files]

    logger.info(f"正在清理结果目录：{target_dir}")

    for filename in os.listdir(target_dir):
        file_path = os.path.join(target_dir, filename)

        if os.path.abspath(file_path) in exclude_files_abs:
            logger.debug(f"跳过排除的文件：{file_path}")
            continue

        try:
            if os.path.isfile(file_path) or os.path.islink(file_path):
                os.unlink(file_path)
                logger.debug(f"已删除文件：{file_path}")
            elif os.path.isdir(file_path):
                shutil.rmtree(file_path)
                logger.debug(f"已删除目录：{file_path}")
        except Exception as e:
            logger.error(f"删除 {file_path} 失败：{e}")
            raise

    logger.info(f"结果目录清理完成：{target_dir}")


def ensure_directory_exists(path: str):
    """确保目录存在"""
    os.makedirs(path, exist_ok=True)
    logger.debug(f"确保目录存在：{path}")
