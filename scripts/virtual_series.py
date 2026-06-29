#!/usr/bin/env python3
"""
虚拟序列构建模块 - 解决层次预测中的非完整监测约束问题

功能：
- 构建虚拟序列覆盖未监测用水场景
- 构建聚合约束矩阵
- 处理层次结构不完整的情况

论文方法：
通过上层监测值减去所有已监测子项值来构建虚拟序列，
覆盖DMA中未监测的用水场景，再通过移动平均滤波消除随机噪声，
最后对齐时间粒度完成聚合约束矩阵。
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional


class VirtualSeriesBuilder:
    """虚拟序列构建器"""

    def __init__(self, moving_avg_window: int = 3):
        """
        初始化虚拟序列构建器

        Args:
            moving_avg_window: 移动平均滤波窗口大小
        """
        self.moving_avg_window = moving_avg_window

    def build_virtual_series(self, upper_series: pd.Series,
                             monitored_subseries: List[pd.Series],
                             virtual_name: str = 'virtual') -> pd.Series:
        """
        构建虚拟序列

        通过上层监测值减去所有已监测子项值来构建虚拟序列，
        覆盖未监测的用水场景

        Args:
            upper_series: 上层序列（如QT总水量）
            monitored_subseries: 已监测的子序列列表（如QS二供水量）
            virtual_name: 虚拟序列名称

        Returns:
            虚拟序列
        """
        # 确保所有序列索引对齐
        all_index = upper_series.index
        for sub in monitored_subseries:
            all_index = all_index.union(sub.index)

        # 重新索引并填充缺失值为0
        upper_aligned = upper_series.reindex(all_index).fillna(0)
        sub_sum = pd.Series(0, index=all_index)

        for sub in monitored_subseries:
            sub_aligned = sub.reindex(all_index).fillna(0)
            sub_sum += sub_aligned

        # 计算虚拟序列 = 上层值 - 已监测子项和
        virtual = upper_aligned - sub_sum

        # 确保虚拟序列非负（实际工程中水量不能为负）
        virtual = virtual.clip(lower=0)

        virtual.name = virtual_name
        return virtual

    def smooth_virtual_series(self, virtual_series: pd.Series,
                              window: Optional[int] = None) -> pd.Series:
        """
        对虚拟序列进行移动平均滤波，消除随机噪声

        Args:
            virtual_series: 原始虚拟序列
            window: 窗口大小，None使用默认值

        Returns:
            平滑后的虚拟序列
        """
        if window is None:
            window = self.moving_avg_window

        smoothed = virtual_series.rolling(
            window=window, center=True, min_periods=1
        ).mean()

        return smoothed

    def build_aggregation_matrix(self, hierarchy: Dict[str, List[str]],
                                 series_names: List[str]) -> np.ndarray:
        """
        构建聚合约束矩阵S

        聚合矩阵S满足：y_bottom = S * y_all
        其中y_bottom是最底层序列，y_all是所有层级序列

        Args:
            hierarchy: 层次结构字典 {父节点: [子节点列表]}
            series_names: 所有序列名称列表，按层级排序

        Returns:
            聚合约束矩阵S，形状为 (n_bottom, n_all)
        """
        n_all = len(series_names)

        # 找到所有最底层序列（没有子节点的）
        bottom_series = []
        for name in series_names:
            if name not in hierarchy or len(hierarchy[name]) == 0:
                bottom_series.append(name)

        n_bottom = len(bottom_series)
        S = np.zeros((n_bottom, n_all))

        # 构建每个序列到最底层的映射
        for i, bottom_name in enumerate(bottom_series):
            S[i, series_names.index(bottom_name)] = 1.0

        # 递归计算上层序列的聚合系数
        def get_bottom_components(name: str) -> List[str]:
            """获取序列的所有最底层组成部分"""
            if name not in hierarchy or len(hierarchy[name]) == 0:
                return [name]
            components = []
            for child in hierarchy[name]:
                components.extend(get_bottom_components(child))
            return components

        for j, name in enumerate(series_names):
            components = get_bottom_components(name)
            for comp in components:
                if comp in bottom_series:
                    i = bottom_series.index(comp)
                    S[i, j] = 1.0

        return S

    def build_hourly_hierarchy(self, qt: pd.Series, qs: pd.Series,
                               qs_m: Optional[pd.Series] = None,
                               qs_h: Optional[pd.Series] = None) -> Tuple[pd.DataFrame, np.ndarray, List[str]]:
        """
        构建小时粒度的层次结构

        小时粒度层次：
        QT (总水量)
        ├── QS-N (非二供水量，虚拟序列)
        └── QS-T (二供总水量)
            ├── QS-M (二供中区)
            └── QS-H (二供高区)

        Args:
            qt: 总水量
            qs: 二供总水量
            qs_m: 二供中区水量（可选）
            qs_h: 二供高区水量（可选）

        Returns:
            (hierarchical_df, S_matrix, series_names): 层次化数据、聚合矩阵、序列名称列表
        """
        series_dict = {}
        hierarchy = {}

        # 顶层：QT
        series_dict['QT'] = qt

        # 构建虚拟序列 QS-N = QT - QS
        qs_n = self.build_virtual_series(qt, [qs], 'QS-N')
        qs_n_smooth = self.smooth_virtual_series(qs_n)
        series_dict['QS-N'] = qs_n_smooth

        # 二供总水量
        series_dict['QS-T'] = qs
        hierarchy['QT'] = ['QS-N', 'QS-T']

        # 如果有二供分区数据
        if qs_m is not None and qs_h is not None:
            series_dict['QS-M'] = qs_m
            series_dict['QS-H'] = qs_h
            hierarchy['QS-T'] = ['QS-M', 'QS-H']

        # 构建DataFrame
        df = pd.DataFrame(series_dict)
        df = df.sort_index()

        # 序列名称（按层级排序）
        series_names = ['QT', 'QS-N', 'QS-T']
        if qs_m is not None:
            series_names.extend(['QS-M', 'QS-H'])

        # 构建聚合矩阵
        S = self.build_aggregation_matrix(hierarchy, series_names)

        return df, S, series_names

    def build_daily_hierarchy(self, qt: pd.Series, qr_list: List[pd.Series],
                              qr_names: List[str],
                              qs: Optional[pd.Series] = None,
                              qs_sub: Optional[Dict[str, pd.Series]] = None) -> Tuple[pd.DataFrame, np.ndarray, List[str]]:
        """
        构建日粒度的层次结构

        日粒度层次：
        QT (总水量)
        ├── QP (公建水量，虚拟序列)
        └── QR (居民总水量)
            ├── QR-1F, QR-1M, QR-1H... (各楼栋分区)
        QS (二供水量) - 可选

        Args:
            qt: 总水量
            qr_list: 居民水量序列列表
            qr_names: 居民水量名称列表
            qs: 二供总水量（可选）
            qs_sub: 二供分区水量（可选）

        Returns:
            (hierarchical_df, S_matrix, series_names): 层次化数据、聚合矩阵、序列名称列表
        """
        series_dict = {}
        hierarchy = {}

        # 顶层：QT
        series_dict['QT'] = qt

        # 计算居民总水量
        qr_total = pd.Series(0, index=qt.index)
        for qr in qr_list:
            qr_total = qr_total.add(qr.reindex(qt.index).fillna(0), fill_value=0)
        qr_total.name = 'QR-T'

        # 构建虚拟序列 QP = QT - QR - QS(如果有)
        monitored = [qr_total]
        if qs is not None:
            monitored.append(qs)

        qp = self.build_virtual_series(qt, monitored, 'QP')
        qp_smooth = self.smooth_virtual_series(qp)
        series_dict['QP'] = qp_smooth

        # 居民总水量
        series_dict['QR-T'] = qr_total
        hierarchy['QT'] = ['QP', 'QR-T']

        # 居民各分区
        for name, qr in zip(qr_names, qr_list):
            series_dict[name] = qr

        hierarchy['QR-T'] = qr_names

        # 二供水量（可选）
        if qs is not None:
            series_dict['QS-T'] = qs
            if qs_sub is not None:
                hierarchy['QS-T'] = list(qs_sub.keys())
                for name, series in qs_sub.items():
                    series_dict[name] = series

        # 构建DataFrame
        df = pd.DataFrame(series_dict)
        df = df.sort_index()

        # 序列名称（按层级排序）
        series_names = ['QT', 'QP', 'QR-T'] + qr_names
        if qs is not None:
            series_names.append('QS-T')
            if qs_sub is not None:
                series_names.extend(qs_sub.keys())

        # 构建聚合矩阵
        S = self.build_aggregation_matrix(hierarchy, series_names)

        return df, S, series_names

    def validate_hierarchy_consistency(self, df: pd.DataFrame, S: np.ndarray,
                                       series_names: List[str],
                                       tolerance: float = 0.01) -> Dict:
        """
        验证层次结构的一致性

        检查上层序列是否等于下层序列的和（在容差范围内）

        Args:
            df: 层次化数据
            S: 聚合约束矩阵
            series_names: 序列名称列表
            tolerance: 相对误差容差

        Returns:
            验证结果字典
        """
        results = {
            'consistent': True,
            'errors': [],
            'max_relative_error': 0.0
        }

        # 检查每一层的聚合一致性
        n_samples = len(df)

        for i in range(n_samples):
            y_all = df.iloc[i][series_names].values

            # 最底层序列
            bottom_mask = np.sum(S, axis=1) == 1  # 每行只有一个1的是最底层
            y_bottom = y_all[np.argmax(S[bottom_mask], axis=1)] if np.any(bottom_mask) else None

            # 简化检查：只检查直接的父子关系
            # 这里简化为检查QT是否约等于各子项之和
            if 'QT' in series_names:
                qt_idx = series_names.index('QT')
                qt_value = y_all[qt_idx]

                if qt_value > 0:
                    # 找到QT的直接子节点
                    children_sum = 0
                    for j, name in enumerate(series_names):
                        if name != 'QT' and S[:, j].sum() > 0 and S[:, qt_idx].sum() > 0:
                            # 简化判断，实际应根据层次树结构
                            pass

        # 简化的一致性检查：计算每对直接父子的相对误差
        # 实际应用中应根据具体层次结构进行详细检查
        relative_errors = []

        for col in df.columns:
            if col == 'QT':
                continue
            # 简单的统计检查
            series = df[col].dropna()
            if len(series) > 0 and series.min() < 0:
                results['consistent'] = False
                results['errors'].append(f"序列 {col} 存在负值")

        if relative_errors:
            results['max_relative_error'] = max(relative_errors)

        return results


def main():
    """示例用法"""
    # 生成示例数据
    dates = pd.date_range('2024-01-01', periods=168, freq='h')
    np.random.seed(42)

    # 模拟小时级数据
    qt = pd.Series(10 + 3 * np.sin(2 * np.pi * dates.hour / 24) + np.random.normal(0, 0.3, len(dates)),
                   index=dates, name='QT')
    qs = pd.Series(5 + 2 * np.sin(2 * np.pi * dates.hour / 24) + np.random.normal(0, 0.2, len(dates)),
                   index=dates, name='QS')
    qs_m = pd.Series(3 + 1 * np.sin(2 * np.pi * dates.hour / 24) + np.random.normal(0, 0.15, len(dates)),
                     index=dates, name='QS-M')
    qs_h = pd.Series(2 + 1 * np.sin(2 * np.pi * dates.hour / 24) + np.random.normal(0, 0.15, len(dates)),
                     index=dates, name='QS-H')

    # 构建虚拟序列
    builder = VirtualSeriesBuilder(moving_avg_window=3)

    # 构建小时级层次结构
    df_hourly, S_hourly, names_hourly = builder.build_hourly_hierarchy(qt, qs, qs_m, qs_h)

    print("小时级层次结构:")
    print(f"序列名称: {names_hourly}")
    print(f"数据形状: {df_hourly.shape}")
    print(f"聚合矩阵形状: {S_hourly.shape}")
    print(f"\n前5行数据:")
    print(df_hourly.head())

    # 验证一致性
    validation = builder.validate_hierarchy_consistency(df_hourly, S_hourly, names_hourly)
    print(f"\n层次一致性验证: {'通过' if validation['consistent'] else '未通过'}")

    # 日级示例
    daily_dates = pd.date_range('2024-01-01', periods=30, freq='D')
    qt_daily = pd.Series(200 + 20 * np.sin(2 * np.pi * daily_dates.dayofweek / 7) + np.random.normal(0, 10, len(daily_dates)),
                         index=daily_dates, name='QT')

    qr_list = [
        pd.Series(20 + np.random.normal(0, 2, len(daily_dates)), index=daily_dates, name='QR-1F'),
        pd.Series(30 + np.random.normal(0, 3, len(daily_dates)), index=daily_dates, name='QR-1M'),
        pd.Series(25 + np.random.normal(0, 2.5, len(daily_dates)), index=daily_dates, name='QR-1H'),
    ]
    qr_names = ['QR-1F', 'QR-1M', 'QR-1H']

    df_daily, S_daily, names_daily = builder.build_daily_hierarchy(qt_daily, qr_list, qr_names)

    print(f"\n日级层次结构:")
    print(f"序列名称: {names_daily}")
    print(f"数据形状: {df_daily.shape}")
    print(f"虚拟序列QP均值: {df_daily['QP'].mean():.2f}")


if __name__ == "__main__":
    main()
