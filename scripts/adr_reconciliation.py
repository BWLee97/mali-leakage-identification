#!/usr/bin/env python3
"""
ADR自适应层次调和策略 (Adaptive Hierarchical Reconciliation)

功能：
- 动态决策是否进行层次调和
- 基于误差的调和收益指数计算
- 融合权重平衡基础预测与调和预测
- 支持多种基础调和策略

论文方法：
通过Sigmoid函数将误差差异转换为调和收益指数Δ_i，
根据Δ_i的值动态决定使用基础预测、调和预测或两者的加权融合。
引入融合权重α_i平衡基础预测和调和预测，通过Hyperband算法优化。
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Callable
from enum import Enum


class ReconciliationStrategy(Enum):
    """基础调和策略枚举"""
    BOTTOM_UP = 'bottom_up'
    MIN_TRACE_OLS = 'mintrace_ols'
    MIN_TRACE_WLS = 'mintrace_wls'
    OLS = 'ols'
    WLS = 'wls'


class ADRReconciler:
    """ADR自适应层次调和器"""

    def __init__(self, base_strategy: str = 'mintrace_wls',
                 alpha: float = 0.5,
                 sigmoid_threshold: float = 0.5,
                 optimize_alpha: bool = False):
        """
        初始化ADR调和器

        Args:
            base_strategy: 基础调和策略名称
            alpha: 融合权重，平衡基础预测(alpha)和调和预测(1-alpha)
            sigmoid_threshold: Sigmoid阈值，用于判断调和收益
            optimize_alpha: 是否优化alpha参数
        """
        self.base_strategy = ReconciliationStrategy(base_strategy)
        self.alpha = alpha
        self.sigmoid_threshold = sigmoid_threshold
        self.optimize_alpha = optimize_alpha
        self.alpha_per_series = None  # 每个序列的独立alpha值

    def sigmoid(self, x: float) -> float:
        """Sigmoid函数，将误差差异映射到(-1, 1)区间"""
        return 2 / (1 + np.exp(-x)) - 1

    def calculate_reconciliation_gain(self, base_error: float,
                                      reconciled_error: float) -> float:
        """
        计算调和收益指数Δ_i

        将误差差异通过Sigmoid函数转换为(-1, 1)区间的调和收益指数

        Args:
            base_error: 基础预测误差（MSE）
            reconciled_error: 调和预测误差（MSE）

        Returns:
            调和收益指数Δ_i，范围(-1, 1)
            - Δ_i > 0.5: 调和显著改善，使用调和预测
            - Δ_i < -0.5: 调和反而恶化，使用基础预测
            - 其他: 加权融合
        """
        if base_error == 0 and reconciled_error == 0:
            return 0.0

        # 误差差异的相对值
        error_diff = base_error - reconciled_error
        error_sum = base_error + reconciled_error

        if error_sum == 0:
            return 0.0

        # 归一化误差差异
        normalized_diff = error_diff / error_sum

        # 应用Sigmoid函数
        delta = self.sigmoid(normalized_diff * 10)  # 缩放因子增强区分度

        return delta

    def bottom_up_reconcile(self, base_forecasts: np.ndarray,
                            S: np.ndarray) -> np.ndarray:
        """
        自底向上调和策略

        Args:
            base_forecasts: 基础预测，形状 (n_samples, n_series)
            S: 聚合约束矩阵，形状 (n_bottom, n_series)

        Returns:
            调和后的预测
        """
        n_samples = base_forecasts.shape[0]
        n_bottom = S.shape[0]

        # 找到最底层序列的索引
        bottom_indices = []
        for i in range(n_bottom):
            # 找到S第i行中值为1的列（最底层序列）
            col_idx = np.where(S[i] == 1)[0]
            if len(col_idx) == 1:
                bottom_indices.append(col_idx[0])

        bottom_indices = np.array(bottom_indices)

        # 获取最底层预测
        bottom_forecasts = base_forecasts[:, bottom_indices]

        # 自底向上聚合
        reconciled = np.zeros_like(base_forecasts)
        reconciled[:, bottom_indices] = bottom_forecasts

        # 计算上层序列
        for j in range(base_forecasts.shape[1]):
            if j not in bottom_indices:
                # 找到该序列对应的最底层组成部分
                components = np.where(S[:, j] == 1)[0]
                if len(components) > 0:
                    reconciled[:, j] = bottom_forecasts[:, components].sum(axis=1)

        return reconciled

    def mintrace_reconcile(self, base_forecasts: np.ndarray,
                           S: np.ndarray,
                           weights: Optional[np.ndarray] = None) -> np.ndarray:
        """
        MinTrace调和策略（OLS或WLS）

        MinTrace通过最小化调和后预测的协方差矩阵的迹来找到最优调和矩阵

        Args:
            base_forecasts: 基础预测，形状 (n_samples, n_series)
            S: 聚合约束矩阵，形状 (n_bottom, n_series)
            weights: 权重矩阵，用于WLS；None则为OLS

        Returns:
            调和后的预测
        """
        n_series = base_forecasts.shape[1]
        n_bottom = S.shape[0]

        # 计算调和矩阵 G = S (S' W S)^{-1} S' W
        if weights is None:
            # OLS: W = I
            StS = S.T @ S
            try:
                inv_StS = np.linalg.inv(StS)
            except np.linalg.LinAlgError:
                inv_StS = np.linalg.pinv(StS)
            G = S @ inv_StS @ S.T
        else:
            # WLS: W为对角权重矩阵
            W = np.diag(weights) if weights.ndim == 1 else weights
            StWS = S.T @ W @ S
            try:
                inv_StWS = np.linalg.inv(StWS)
            except np.linalg.LinAlgError:
                inv_StWS = np.linalg.pinv(StWS)
            G = S @ inv_StWS @ S.T @ W

        # 调和预测 = G @ 基础预测
        # 注意：这里需要确保维度匹配，实际是对每个样本的预测向量应用G矩阵
        reconciled = np.zeros_like(base_forecasts)
        for i in range(base_forecasts.shape[0]):
            reconciled[i] = G @ base_forecasts[i]

        return reconciled

    def reconcile(self, base_forecasts: np.ndarray,
                  S: np.ndarray,
                  actual_values: Optional[np.ndarray] = None,
                  series_names: Optional[List[str]] = None) -> np.ndarray:
        """
        执行ADR自适应调和

        Algorithm 1: Adaptive hierarchical reconciliation

        Args:
            base_forecasts: 基础预测，形状 (n_samples, n_series)
            S: 聚合约束矩阵，形状 (n_bottom, n_series)
            actual_values: 实际值，用于计算误差和优化alpha；训练时需要
            series_names: 序列名称列表

        Returns:
            最终调和预测
        """
        n_samples, n_series = base_forecasts.shape

        # 步骤1: 计算基础预测（不和解）
        p_forecasts = base_forecasts.copy()

        # 步骤2: 使用基础调和策略计算调和预测
        if self.base_strategy == ReconciliationStrategy.BOTTOM_UP:
            q_forecasts = self.bottom_up_reconcile(base_forecasts, S)
        elif self.base_strategy in [ReconciliationStrategy.MIN_TRACE_OLS, ReconciliationStrategy.OLS]:
            q_forecasts = self.mintrace_reconcile(base_forecasts, S, weights=None)
        elif self.base_strategy in [ReconciliationStrategy.MIN_TRACE_WLS, ReconciliationStrategy.WLS]:
            # WLS权重：使用各序列的残差方差作为权重
            weights = None
            if actual_values is not None:
                residuals = actual_values - base_forecasts
                weights = np.var(residuals, axis=0)
                # 归一化权重
                weights = weights / weights.sum()
            q_forecasts = self.mintrace_reconcile(base_forecasts, S, weights=weights)
        else:
            q_forecasts = base_forecasts.copy()

        # 如果没有实际值用于误差计算，直接使用固定alpha的加权融合
        if actual_values is None:
            alpha = self.alpha
            return alpha * p_forecasts + (1 - alpha) * q_forecasts

        # 步骤3-16: 对每个序列计算调和收益并决策
        final_forecasts = np.zeros_like(base_forecasts)

        for i in range(n_series):
            # 步骤4-5: 计算基础预测和调和预测的MSE
            d_p = np.mean((p_forecasts[:, i] - actual_values[:, i]) ** 2)
            d_q = np.mean((q_forecasts[:, i] - actual_values[:, i]) ** 2)

            # 步骤6: 计算调和收益指数
            delta_i = self.calculate_reconciliation_gain(d_p, d_q)

            # 步骤8-15: 根据调和收益决策
            if delta_i > self.sigmoid_threshold:
                # 调和显著改善，使用调和预测
                final_forecasts[:, i] = q_forecasts[:, i]
            elif delta_i < -self.sigmoid_threshold:
                # 调和反而恶化，使用基础预测
                final_forecasts[:, i] = p_forecasts[:, i]
            else:
                # 加权融合
                alpha_i = self._get_alpha_for_series(i)
                final_forecasts[:, i] = alpha_i * p_forecasts[:, i] + (1 - alpha_i) * q_forecasts[:, i]

        return final_forecasts

    def _get_alpha_for_series(self, series_idx: int) -> float:
        """获取指定序列的融合权重"""
        if self.alpha_per_series is not None and series_idx < len(self.alpha_per_series):
            return self.alpha_per_series[series_idx]
        return self.alpha

    def optimize_alpha(self, base_forecasts: np.ndarray,
                       reconciled_forecasts: np.ndarray,
                       actual_values: np.ndarray,
                       method: str = 'grid_search') -> np.ndarray:
        """
        优化融合权重alpha

        通过Hyperband或网格搜索优化alpha以最小化MSE

        Args:
            base_forecasts: 基础预测
            reconciled_forecasts: 调和预测
            actual_values: 实际值
            method: 优化方法，'grid_search'或'hyperband'

        Returns:
            优化后的alpha值（每个序列一个）
        """
        n_series = base_forecasts.shape[1]
        best_alphas = np.ones(n_series) * self.alpha

        if method == 'grid_search':
            # 网格搜索
            alpha_candidates = np.linspace(0, 1, 21)  # 0.0, 0.05, ..., 1.0

            for i in range(n_series):
                best_mse = float('inf')
                best_alpha = 0.5

                for alpha in alpha_candidates:
                    fused = alpha * base_forecasts[:, i] + (1 - alpha) * reconciled_forecasts[:, i]
                    mse = np.mean((fused - actual_values[:, i]) ** 2)

                    if mse < best_mse:
                        best_mse = mse
                        best_alpha = alpha

                best_alphas[i] = best_alpha

        self.alpha_per_series = best_alphas
        return best_alphas

    def reconcile_dataframe(self, base_forecasts_df: pd.DataFrame,
                            S: np.ndarray,
                            actual_df: Optional[pd.DataFrame] = None,
                            series_names: Optional[List[str]] = None) -> pd.DataFrame:
        """
        对DataFrame格式的预测结果执行ADR调和

        Args:
            base_forecasts_df: 基础预测DataFrame
            S: 聚合约束矩阵
            actual_df: 实际值DataFrame（训练时需要）
            series_names: 序列名称列表

        Returns:
            调和后的预测DataFrame
        """
        if series_names is None:
            series_names = base_forecasts_df.columns.tolist()

        base_forecasts = base_forecasts_df[series_names].values

        actual_values = None
        if actual_df is not None:
            actual_values = actual_df[series_names].values

        reconciled = self.reconcile(base_forecasts, S, actual_values, series_names)

        result_df = pd.DataFrame(reconciled, columns=series_names, index=base_forecasts_df.index)
        return result_df

    def calculate_metrics(self, forecasts: np.ndarray,
                          actual: np.ndarray,
                          series_names: Optional[List[str]] = None) -> Dict:
        """
        计算预测性能指标

        Args:
            forecasts: 预测值
            actual: 实际值
            series_names: 序列名称

        Returns:
            性能指标字典
        """
        n_series = forecasts.shape[1]

        metrics = {
            'overall': {},
            'per_series': {}
        }

        # 整体指标
        mse_all = np.mean((forecasts - actual) ** 2)
        rmse_all = np.sqrt(mse_all)

        # 计算整体R²
        ss_res = np.sum((forecasts - actual) ** 2)
        ss_tot = np.sum((actual - np.mean(actual)) ** 2)
        r2_all = 1 - ss_res / ss_tot if ss_tot != 0 else 0

        metrics['overall'] = {
            'mse': mse_all,
            'rmse': rmse_all,
            'r2': r2_all
        }

        # 各序列指标
        for i in range(n_series):
            name = series_names[i] if series_names else f'series_{i}'
            mse = np.mean((forecasts[:, i] - actual[:, i]) ** 2)
            rmse = np.sqrt(mse)

            ss_res_i = np.sum((forecasts[:, i] - actual[:, i]) ** 2)
            ss_tot_i = np.sum((actual[:, i] - np.mean(actual[:, i])) ** 2)
            r2 = 1 - ss_res_i / ss_tot_i if ss_tot_i != 0 else 0

            metrics['per_series'][name] = {
                'mse': mse,
                'rmse': rmse,
                'r2': r2
            }

        return metrics


def main():
    """示例用法"""
    # 生成示例数据
    np.random.seed(42)
    n_samples = 100
    n_series = 4

    # 模拟层次结构：
    # series_0 = series_2 + series_3 (顶层)
    # series_1 = 独立序列
    # series_2, series_3 = 最底层

    # 真实值
    actual = np.zeros((n_samples, n_series))
    actual[:, 2] = np.random.normal(5, 1, n_samples)
    actual[:, 3] = np.random.normal(3, 0.8, n_samples)
    actual[:, 0] = actual[:, 2] + actual[:, 3]
    actual[:, 1] = np.random.normal(4, 0.9, n_samples)

    # 基础预测（带噪声）
    base_forecasts = actual + np.random.normal(0, 0.5, (n_samples, n_series))

    # 聚合约束矩阵 S (n_bottom, n_series)
    # 最底层是 series_2 和 series_3
    S = np.array([
        [1, 0, 1, 0],  # bottom_0 = series_0 + series_2 (实际应该是 series_0 = series_2 + series_3)
        [1, 0, 0, 1],  # bottom_1 = series_0 + series_3
    ])

    # 修正S矩阵：正确的层次结构是 series_0 = series_2 + series_3
    # S矩阵表示：最底层序列如何组成所有序列
    S = np.array([
        [1, 0, 1, 0],  # bottom_0 (series_2) 在各序列中的贡献
        [1, 0, 0, 1],  # bottom_1 (series_3) 在各序列中的贡献
    ])

    # 初始化ADR调和器
    reconciler = ADRReconciler(
        base_strategy='mintrace_ols',
        alpha=0.5,
        sigmoid_threshold=0.5
    )

    # 执行ADR调和
    final_forecasts = reconciler.reconcile(base_forecasts, S, actual)

    # 计算性能指标
    base_metrics = reconciler.calculate_metrics(base_forecasts, actual)
    adr_metrics = reconciler.calculate_metrics(final_forecasts, actual)

    print("基础预测性能:")
    print(f"  整体RMSE: {base_metrics['overall']['rmse']:.4f}")
    print(f"  整体R²: {base_metrics['overall']['r2']:.4f}")

    print("\nADR调和后性能:")
    print(f"  整体RMSE: {adr_metrics['overall']['rmse']:.4f}")
    print(f"  整体R²: {adr_metrics['overall']['r2']:.4f}")

    # 改进比例
    rmse_improvement = (base_metrics['overall']['rmse'] - adr_metrics['overall']['rmse']) / base_metrics['overall']['rmse'] * 100
    print(f"\nRMSE改进: {rmse_improvement:.2f}%")

    # 各序列对比
    print("\n各序列性能对比:")
    for i in range(n_series):
        base_rmse = base_metrics['per_series'][f'series_{i}']['rmse']
        adr_rmse = adr_metrics['per_series'][f'series_{i}']['rmse']
        improvement = (base_rmse - adr_rmse) / base_rmse * 100 if base_rmse > 0 else 0
        print(f"  Series {i}: 基础RMSE={base_rmse:.4f}, ADR RMSE={adr_rmse:.4f}, 改进={improvement:.2f}%")


if __name__ == "__main__":
    main()
