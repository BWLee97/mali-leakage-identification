#!/usr/bin/env python3
"""
数据预处理模块 - DMA水量数据预处理工具

功能：
- 缺失值填充（周期性插值）
- 异常值掩码（漏损事件掩码）
- 移动平均滤波
- 时间粒度对齐
- 训练集/测试集划分
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional


class DataPreprocessor:
    """DMA水量数据预处理器"""

    def __init__(self, period: int = 24, moving_avg_window: int = 3):
        """
        初始化数据预处理器

        Args:
            period: 数据周期，小时级数据默认为24（小时），日级数据默认为7（天）
            moving_avg_window: 移动平均窗口大小
        """
        self.period = period
        self.moving_avg_window = moving_avg_window

    def mask_leakage_events(self, df: pd.DataFrame, leakage_timestamps: List[pd.Timestamp],
                            columns: Optional[List[str]] = None) -> pd.DataFrame:
        """
        掩码漏损事件，将漏损时段的数据设为缺失值

        Args:
            df: 输入数据DataFrame，索引为时间戳
            leakage_timestamps: 漏损事件时间戳列表
            columns: 需要掩码的列名，None表示所有数值列

        Returns:
            掩码后的DataFrame
        """
        df_masked = df.copy()
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()

        for ts in leakage_timestamps:
            if ts in df_masked.index:
                df_masked.loc[ts, columns] = np.nan

        return df_masked

    def periodic_imputation(self, df: pd.DataFrame, columns: Optional[List[str]] = None,
                            max_iter: int = 10) -> pd.DataFrame:
        """
        周期性插值填充缺失值

        基于数据的周期性特征，使用同期历史数据填充缺失值

        Args:
            df: 输入数据DataFrame，索引为时间戳
            columns: 需要填充的列名，None表示所有数值列
            max_iter: 最大迭代次数

        Returns:
            填充后的DataFrame
        """
        df_filled = df.copy()
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()

        for col in columns:
            series = df_filled[col].copy()
            n_missing = series.isna().sum()

            if n_missing == 0:
                continue

            for _ in range(max_iter):
                # 计算周期平均值
                period_means = {}
                for i in range(self.period):
                    period_values = series[series.index.hour == i] if self.period == 24 else \
                                    series[series.index.dayofweek == i]
                    period_means[i] = period_values.mean()

                # 填充缺失值
                for idx in series[series.isna()].index:
                    period_idx = idx.hour if self.period == 24 else idx.dayofweek
                    series.loc[idx] = period_means[period_idx]

                if series.isna().sum() == 0:
                    break

            df_filled[col] = series

        return df_filled

    def moving_average_filter(self, df: pd.DataFrame, columns: Optional[List[str]] = None,
                              window: Optional[int] = None) -> pd.DataFrame:
        """
        移动平均滤波，消除随机噪声

        Args:
            df: 输入数据DataFrame
            columns: 需要滤波的列名，None表示所有数值列
            window: 窗口大小，None使用默认值

        Returns:
            滤波后的DataFrame
        """
        if window is None:
            window = self.moving_avg_window

        df_filtered = df.copy()
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()

        for col in columns:
            df_filtered[col] = df_filtered[col].rolling(
                window=window, center=True, min_periods=1
            ).mean()

        return df_filtered

    def align_time_granularity(self, dfs: Dict[str, pd.DataFrame],
                               target_freq: str = 'h') -> Dict[str, pd.DataFrame]:
        """
        对齐不同数据源的时间粒度

        Args:
            dfs: 数据字典，key为数据名，value为DataFrame
            target_freq: 目标频率，'h'为小时，'D'为天

        Returns:
            对齐后的数据字典
        """
        aligned = {}
        for name, df in dfs.items():
            df_resampled = df.resample(target_freq).mean()
            aligned[name] = df_resampled
        return aligned

    def build_hierarchical_dataset(self, hourly_data: pd.DataFrame,
                                   daily_data: pd.DataFrame,
                                   hierarchy_map: Dict[str, List[str]]) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        构建层次化数据集

        Args:
            hourly_data: 小时级数据
            daily_data: 日级数据
            hierarchy_map: 层次映射关系，{上层序列名: [下层序列名列表]}

        Returns:
            (hourly_hierarchy, daily_hierarchy): 小时级和日级层次化数据集
        """
        # 确保时间索引正确
        hourly_data = hourly_data.sort_index()
        daily_data = daily_data.sort_index()

        return hourly_data, daily_data

    def train_test_split(self, df: pd.DataFrame, test_ratio: float = 0.2,
                         reverse: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        训练集/测试集划分

        遵循时间序列预测的样本外评估原则，默认取最后20%作为测试集

        Args:
            df: 输入数据DataFrame
            test_ratio: 测试集比例
            reverse: 是否反向遍历取最后部分作为测试集

        Returns:
            (train_df, test_df): 训练集和测试集
        """
        n_total = len(df)
        n_test = int(n_total * test_ratio)

        if reverse:
            # 取最后部分作为测试集
            test_df = df.iloc[-n_test:]
            train_df = df.iloc[:-n_test]
        else:
            # 取前部分作为测试集
            test_df = df.iloc[:n_test]
            train_df = df.iloc[n_test:]

        return train_df, test_df

    def preprocess_pipeline(self, df: pd.DataFrame,
                            leakage_timestamps: Optional[List[pd.Timestamp]] = None,
                            do_mask: bool = True,
                            do_impute: bool = True,
                            do_filter: bool = True) -> pd.DataFrame:
        """
        完整的数据预处理流水线

        Args:
            df: 原始数据
            leakage_timestamps: 漏损事件时间戳
            do_mask: 是否执行漏损掩码
            do_impute: 是否执行缺失值填充
            do_filter: 是否执行移动平均滤波

        Returns:
            预处理后的数据
        """
        result = df.copy()

        # 步骤1: 掩码漏损事件
        if do_mask and leakage_timestamps is not None:
            result = self.mask_leakage_events(result, leakage_timestamps)

        # 步骤2: 缺失值填充
        if do_impute:
            result = self.periodic_imputation(result)

        # 步骤3: 移动平均滤波
        if do_filter:
            result = self.moving_average_filter(result)

        return result


def main():
    """示例用法"""
    # 生成示例数据
    dates = pd.date_range('2024-01-01', periods=720, freq='h')
    np.random.seed(42)

    # 模拟有周期性的水量数据
    base_flow = 10 + 5 * np.sin(2 * np.pi * dates.hour / 24)
    noise = np.random.normal(0, 0.5, len(dates))
    qt = base_flow + noise

    df = pd.DataFrame({'QT': qt}, index=dates)

    # 模拟一些缺失值
    df.loc[df.sample(50).index, 'QT'] = np.nan

    # 初始化预处理器
    preprocessor = DataPreprocessor(period=24, moving_avg_window=3)

    # 执行预处理
    df_processed = preprocessor.preprocess_pipeline(df, do_mask=False)

    print(f"原始数据缺失值数量: {df['QT'].isna().sum()}")
    print(f"预处理后缺失值数量: {df_processed['QT'].isna().sum()}")
    print(f"预处理后数据形状: {df_processed.shape}")

    # 训练测试划分
    train_df, test_df = preprocessor.train_test_split(df_processed, test_ratio=0.2)
    print(f"训练集大小: {len(train_df)}, 测试集大小: {len(test_df)}")


if __name__ == "__main__":
    main()
