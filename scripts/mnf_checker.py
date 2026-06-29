#!/usr/bin/env python3
"""
MNF夜间最小流量检查工具 (Minimum Night Flow)

功能：
- 计算目标时段的夜间最小流量
- 自适应MNF阈值计算
- 漏损概率评分
- 历史同期MNF对比

论文方法：
MNF是识别漏损事件的金标准。通过计算夜间时段（通常凌晨2:00-4:00）的最小流量，
与历史同期对比，判断是否存在异常升高，从而验证漏损可能性。
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class MNFResult:
    """MNF计算结果"""
    mnf_value: float  # MNF值
    mnf_timestamp: pd.Timestamp  # MNF出现时间
    historical_mean: float  # 历史同期MNF均值
    historical_std: float  # 历史同期MNF标准差
    deviation: float  # 偏离度（标准差倍数）
    leakage_probability: float  # 漏损概率评分（0-1）
    is_anomaly: bool  # 是否异常
    threshold: float  # 异常阈值
    night_period: Tuple[int, int]  # 夜间时段


class MNFChecker:
    """MNF夜间最小流量检查器"""

    def __init__(self,
                 start_hour: int = 2,
                 end_hour: int = 4,
                 threshold_sigma: float = 2.0,
                 min_history_days: int = 14):
        """
        初始化MNF检查器

        Args:
            start_hour: 夜间时段开始小时（24小时制）
            end_hour: 夜间时段结束小时（24小时制）
            threshold_sigma: 异常阈值的标准差倍数
            min_history_days: 最少需要的历史天数
        """
        self.start_hour = start_hour
        self.end_hour = end_hour
        self.threshold_sigma = threshold_sigma
        self.min_history_days = min_history_days

    def extract_night_flows(self, data: pd.Series,
                            date: Optional[pd.Timestamp] = None) -> pd.Series:
        """
        提取指定日期的夜间时段流量数据

        Args:
            data: 时间序列数据（小时级）
            date: 目标日期，None则使用数据中的最后一天

        Returns:
            夜间时段流量数据
        """
        if date is None:
            date = data.index[-1].normalize()

        # 构建夜间时段的时间范围
        # 注意：夜间可能跨天（如23:00-5:00）
        if self.start_hour < self.end_hour:
            # 不跨天
            start_time = date + pd.Timedelta(hours=self.start_hour)
            end_time = date + pd.Timedelta(hours=self.end_hour)
        else:
            # 跨天
            start_time = date + pd.Timedelta(hours=self.start_hour)
            end_time = date + pd.Timedelta(days=1, hours=self.end_hour)

        # 提取夜间数据
        night_data = data[(data.index >= start_time) & (data.index < end_time)]

        return night_data

    def calculate_mnf(self, data: pd.Series,
                      date: Optional[pd.Timestamp] = None) -> Tuple[float, pd.Timestamp]:
        """
        计算指定日期的夜间最小流量

        Args:
            data: 时间序列数据（小时级）
            date: 目标日期

        Returns:
            (mnf_value, mnf_timestamp): MNF值和出现时间
        """
        night_data = self.extract_night_flows(data, date)

        if len(night_data) == 0:
            return np.nan, pd.NaT

        mnf_value = night_data.min()
        mnf_timestamp = night_data.idxmin()

        return mnf_value, mnf_timestamp

    def calculate_historical_mnf(self, data: pd.Series,
                                 end_date: Optional[pd.Timestamp] = None,
                                 n_days: int = 30) -> pd.Series:
        """
        计算历史MNF序列

        Args:
            data: 历史数据
            end_date: 截止日期，None则使用数据最后一天
            n_days: 计算历史天数

        Returns:
            历史MNF序列，索引为日期
        """
        if end_date is None:
            end_date = data.index[-1].normalize()

        historical_mnfs = {}

        for i in range(n_days):
            date = end_date - pd.Timedelta(days=i + 1)
            mnf_value, _ = self.calculate_mnf(data, date)

            if not np.isnan(mnf_value):
                historical_mnfs[date] = mnf_value

        return pd.Series(historical_mnfs).sort_index()

    def check_mnf_anomaly(self, data: pd.Series,
                          check_date: Optional[pd.Timestamp] = None,
                          history_days: int = 30) -> MNFResult:
        """
        检查MNF是否异常

        Args:
            data: 完整的时间序列数据
            check_date: 要检查的日期，None则检查最后一天
            history_days: 使用的历史天数

        Returns:
            MNFResult对象
        """
        if check_date is None:
            check_date = data.index[-1].normalize()

        # 计算当天MNF
        mnf_value, mnf_timestamp = self.calculate_mnf(data, check_date)

        if np.isnan(mnf_value):
            return MNFResult(
                mnf_value=np.nan,
                mnf_timestamp=pd.NaT,
                historical_mean=np.nan,
                historical_std=np.nan,
                deviation=np.nan,
                leakage_probability=0.0,
                is_anomaly=False,
                threshold=np.nan,
                night_period=(self.start_hour, self.end_hour)
            )

        # 计算历史MNF
        historical_mnfs = self.calculate_historical_mnf(data, check_date, history_days)

        if len(historical_mnfs) < self.min_history_days:
            # 历史数据不足，使用默认阈值
            historical_mean = mnf_value * 0.8  # 假设历史均值为当前的80%
            historical_std = mnf_value * 0.2
        else:
            historical_mean = historical_mnfs.mean()
            historical_std = historical_mnfs.std()

        # 计算偏离度
        if historical_std > 0:
            deviation = (mnf_value - historical_mean) / historical_std
        else:
            deviation = 0 if mnf_value <= historical_mean else float('inf')

        # 计算异常阈值
        threshold = historical_mean + self.threshold_sigma * historical_std

        # 判断是否异常
        is_anomaly = mnf_value > threshold

        # 计算漏损概率评分（0-1）
        # 使用Sigmoid函数将偏离度映射到概率
        if deviation <= 0:
            leakage_probability = 0.0
        else:
            # 偏离度越大，概率越高
            # 当deviation = threshold_sigma时，概率约为0.5
            leakage_probability = 1 / (1 + np.exp(-(deviation - self.threshold_sigma)))
            leakage_probability = min(max(leakage_probability, 0.0), 1.0)

        return MNFResult(
            mnf_value=mnf_value,
            mnf_timestamp=mnf_timestamp,
            historical_mean=historical_mean,
            historical_std=historical_std,
            deviation=deviation,
            leakage_probability=leakage_probability,
            is_anomaly=is_anomaly,
            threshold=threshold,
            night_period=(self.start_hour, self.end_hour)
        )

    def check_mnf_for_period(self, data: pd.Series,
                             start_date: pd.Timestamp,
                             end_date: pd.Timestamp,
                             history_days: int = 30) -> pd.DataFrame:
        """
        检查一段时间内每天的MNF异常情况

        Args:
            data: 完整数据
            start_date: 开始日期
            end_date: 结束日期
            history_days: 历史天数

        Returns:
            每日MNF检查结果DataFrame
        """
        results = []
        date_range = pd.date_range(start_date, end_date, freq='D')

        for date in date_range:
            result = self.check_mnf_anomaly(data, date, history_days)
            results.append({
                'date': date,
                'mnf_value': result.mnf_value,
                'mnf_timestamp': result.mnf_timestamp,
                'historical_mean': result.historical_mean,
                'historical_std': result.historical_std,
                'deviation': result.deviation,
                'threshold': result.threshold,
                'is_anomaly': result.is_anomaly,
                'leakage_probability': result.leakage_probability
            })

        return pd.DataFrame(results).set_index('date')

    def get_mnf_report(self, result: MNFResult) -> str:
        """
        生成MNF检查报告文本

        Args:
            result: MNF检查结果

        Returns:
            报告文本
        """
        if np.isnan(result.mnf_value):
            return "夜间最小流量数据不足，无法进行分析。"

        report = f"""
夜间最小流量（MNF）分析报告
{'='*40}
分析时段: 每日 {result.night_period[0]}:00 - {result.night_period[1]}:00
MNF值: {result.mnf_value:.2f} m³
出现时间: {result.mnf_timestamp.strftime('%Y-%m-%d %H:%M')}

历史统计（同期）:
  历史均值: {result.historical_mean:.2f} m³
  历史标准差: {result.historical_std:.2f} m³
  异常阈值: {result.threshold:.2f} m³ (均值 + {self.threshold_sigma}σ)

偏离分析:
  偏离度: {result.deviation:.2f} σ
  异常判定: {'是' if result.is_anomaly else '否'}
  漏损概率评分: {result.leakage_probability:.2%}
"""

        if result.is_anomaly:
            report += """
⚠️ 异常提示:
  当日夜间最小流量显著高于历史同期水平，
  可能存在漏损风险，建议结合其他指标综合判断。
"""
        else:
            report += """
✅ 正常:
  当日夜间最小流量在正常范围内，
  暂未发现明显漏损迹象。
"""

        return report.strip()

    def compare_with_prediction(self, mnf_result: MNFResult,
                                predicted_lower: float,
                                predicted_upper: float) -> Dict:
        """
        将MNF与预测区间对比

        Args:
            mnf_result: MNF检查结果
            predicted_lower: 预测区间下限
            predicted_upper: 预测区间上限

        Returns:
            对比结果字典
        """
        mnf = mnf_result.mnf_value

        in_prediction_interval = predicted_lower <= mnf <= predicted_upper

        # 计算超出预测区间的程度
        if mnf > predicted_upper:
            excess_ratio = (mnf - predicted_upper) / predicted_upper
        elif mnf < predicted_lower:
            excess_ratio = (predicted_lower - mnf) / predicted_lower
        else:
            excess_ratio = 0.0

        # 综合漏损评分
        # 结合MNF异常和预测区间偏离
        combined_score = 0.0
        if mnf_result.is_anomaly:
            combined_score += 0.5
        if not in_prediction_interval and mnf > predicted_upper:
            combined_score += 0.3 * min(excess_ratio, 1.0)

        combined_score = min(combined_score + mnf_result.leakage_probability * 0.2, 1.0)

        return {
            'mnf_value': mnf,
            'prediction_lower': predicted_lower,
            'prediction_upper': predicted_upper,
            'in_prediction_interval': in_prediction_interval,
            'excess_ratio': excess_ratio,
            'combined_leakage_score': combined_score,
            'mnf_anomaly': mnf_result.is_anomaly,
            'prediction_anomaly': not in_prediction_interval and mnf > predicted_upper
        }


def main():
    """示例用法"""
    # 生成示例数据
    np.random.seed(42)
    dates = pd.date_range('2024-01-01', periods=60 * 24, freq='h')

    # 模拟正常的夜间流量模式
    # 白天流量高，夜间流量低
    hour_factor = 5 + 5 * np.sin(2 * np.pi * (dates.hour - 6) / 24)
    base_flow = 10 + hour_factor

    # 添加噪声
    noise = np.random.normal(0, 0.3, len(dates))
    water_flow = base_flow + noise

    # 在最后几天模拟漏损（夜间流量升高）
    leak_start = len(dates) - 7 * 24
    leak_night_mask = (dates.hour >= 2) & (dates.hour <= 4) & (np.arange(len(dates)) >= leak_start)
    water_flow[leak_night_mask] += 2.0  # 夜间流量增加2

    # 创建Series
    flow_series = pd.Series(water_flow, index=dates, name='QT')

    print(f"数据时间范围: {dates[0]} 到 {dates[-1]}")
    print(f"数据点数: {len(flow_series)}")

    # 初始化MNF检查器
    checker = MNFChecker(
        start_hour=2,
        end_hour=4,
        threshold_sigma=2.0,
        min_history_days=14
    )

    # 检查最后一天的MNF
    check_date = dates[-1].normalize()
    result = checker.check_mnf_anomaly(flow_series, check_date, history_days=30)

    print("\n" + "="*50)
    print("单日MNF分析")
    print("="*50)
    print(checker.get_mnf_report(result))

    # 检查最近7天
    print("\n" + "="*50)
    print("最近7天MNF分析")
    print("="*50)

    start_date = check_date - pd.Timedelta(days=6)
    period_results = checker.check_mnf_for_period(flow_series, start_date, check_date, history_days=30)

    print(period_results[['mnf_value', 'historical_mean', 'deviation', 'is_anomaly', 'leakage_probability']].to_string())

    # 与预测区间对比示例
    print("\n" + "="*50)
    print("MNF与预测区间对比")
    print("="*50)

    # 模拟预测区间
    predicted_lower = result.historical_mean - result.historical_std
    predicted_upper = result.historical_mean + result.historical_std

    comparison = checker.compare_with_prediction(result, predicted_lower, predicted_upper)

    print(f"MNF值: {comparison['mnf_value']:.2f}")
    print(f"预测区间: [{comparison['prediction_lower']:.2f}, {comparison['prediction_upper']:.2f}]")
    print(f"是否在预测区间内: {'是' if comparison['in_prediction_interval'] else '否'}")
    print(f"综合漏损评分: {comparison['combined_leakage_score']:.2%}")


if __name__ == "__main__":
    main()
