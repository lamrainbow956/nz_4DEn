"""
运行历史模块

记录和追踪同化运行历史
"""

import json
import os
from datetime import datetime
from typing import List, Dict
import logging

logger = logging.getLogger(__name__)


class RunHistory:
    """
    运行历史管理器

    记录每次同化运行的元数据和结果
    """

    def __init__(self, history_file: str):
        """
        Args:
            history_file: 历史记录文件路径
        """
        self.history_file = history_file
        self._entries = self._load_entries()

    def _load_entries(self) -> List[Dict]:
        """加载现有记录"""
        if not os.path.exists(self.history_file):
            return []

        with open(self.history_file, 'r') as f:
            return json.load(f)

    def record(self, entry: Dict):
        """
        添加运行记录

        Args:
            entry: 记录字典，包含：
                   - date: 运行日期时间
                   - config: 配置信息
                   - status: 运行状态 (success/failed)
                   - metrics: 性能指标
        """
        if 'date' not in entry:
            entry['date'] = datetime.now().isoformat()

        self._entries.append(entry)
        self._save_entries()
        logger.info(f"运行记录已添加：{entry.get('date')}")

    def _save_entries(self):
        """保存记录到文件"""
        os.makedirs(os.path.dirname(self.history_file), exist_ok=True)
        with open(self.history_file, 'w') as f:
            json.dump(self._entries, f, indent=2)

    def load(self,
             status: str = None,
             start_date: str = None,
             end_date: str = None) -> List[Dict]:
        """
        加载历史记录（支持过滤）

        Args:
            status: 按状态过滤
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            entries: 过滤后的记录列表
        """
        entries = self._entries.copy()

        if status:
            entries = [e for e in entries if e.get('status') == status]
        if start_date:
            entries = [e for e in entries if e.get('date', '') >= start_date]
        if end_date:
            entries = [e for e in entries if e.get('date', '') <= end_date]

        return entries

    def get_summary(self) -> Dict:
        """获取运行摘要"""
        total = len(self._entries)
        success = len([e for e in self._entries if e.get('status') == 'success'])
        failed = total - success

        return {
            'total_runs': total,
            'successful': success,
            'failed': failed,
            'success_rate': success / total if total > 0 else 0
        }
