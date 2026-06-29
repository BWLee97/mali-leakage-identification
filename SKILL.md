---
name: mali-leakage-identification
description: 多智能体漏损识别系统（Multi-Agent Leakage Identification, MALI），集成层次时序预测与大语言模型工作流，实现DMA分区多时间粒度下的同步水量评估与可解释性漏损识别。使用场景：供水管网DMA分区漏损检测、水量评估与预测、夜间最小流量(MNF)分析、异常水表识别、漏损事件推理报告生成。当用户需要进行供水管网漏损识别、水量评估、层次时序预测或构建漏损检测工作流时使用此Skill。
---

# MALI 多智能体漏损识别系统

## Overview

MALI（Multi-Agent Leakage Identification）是一种集成层次时序预测与大语言模型的自动化漏损识别系统。基于HINT框架与LighT基础模型实现多尺度水量评估，通过差异化提示词工程构建多智能体协作系统，结合数据库查询、天气查询、日期属性查询与夜间最小流量检查四类工具，实现DMA分区在小时级与日级双时间粒度下的同步水量评估与可解释性漏损识别。

## 核心能力

### 1. 层次时序预测与水量评估

基于HINT（Hierarchically coherent multivariate mixture network）框架，以LighT为基础模型，实现层次化水量时间序列的概率预测，输出95%置信区间。

**关键技术：**
- 虚拟序列构建：解决部分用水子项缺乏监测数据的非完整约束问题
- ADR自适应调和策略：动态决策是否进行层次调和，避免强制一致性导致的误差扩散
- 双时间粒度：小时粒度捕捉短期瞬时波动，日粒度识别长期用水趋势

**使用方法：**
```python
from scripts.hint_prediction import HINTPredictor
from scripts.adr_reconciliation import ADRReconciler
from scripts.virtual_series import VirtualSeriesBuilder

# 构建虚拟序列
vs_builder = VirtualSeriesBuilder()
virtual_series = vs_builder.build(upper_level_data, monitored_subitems)

# HINT预测
predictor = HINTPredictor(base_model='light', input_length=168, output_length=24)
base_predictions = predictor.predict(hierarchical_data)

# ADR自适应调和
reconciler = ADRReconciler(base_strategy='mintracewls', alpha=0.5)
final_predictions = reconciler.reconcile(base_predictions, aggregation_matrix)
```

### 2. 多智能体漏损识别系统（MALI）

基于AgentScope框架构建三智能体协作系统，通过差异化提示词赋予各智能体不同决策倾向，通过投票机制输出最终结果。

**智能体配置：**
- **中立智能体（Qwen）**：平衡漏检与误报风险，负责最终总结
- **激进智能体（Doubao）**：优先降低漏检风险，提高异常信号敏感度
- **保守智能体（DeepSeek）**：优先降低误报风险，仅在证据充分时判定漏损

**使用方法：**
```python
from scripts.mali_system import MALISystem

# 初始化MALI系统
mali = MALISystem(
    db_config={'host': 'localhost', 'database': 'water_dma'},
    weather_api_key='your_api_key',
    agents=['qwen', 'doubao', 'deepseek']
)

# 执行漏损识别
result = mali.identify_leakage(
    dma_id='DMA_A01',
    time_range='2024-01-01 00:00:00 to 2024-01-01 23:00:00',
    granularity='hourly'  # 'hourly' or 'daily'
)

# 输出结果
print(f"漏损判定: {result['verdict']}")
print(f"置信度: {result['confidence']}")
print(f"推理依据: {result['reasoning']}")
```

### 3. 工具集

MALI系统封装四类可调用工具，智能体可根据输入数据特征自主选择工具组合。

#### 数据库查询工具
从数据库检索历史水量、预测水量区间、历史漏损判断等信息。

**支持查询：**
- 历史实测水量数据（小时级/日级）
- 层次预测结果及95%置信区间
- 历史漏损事件记录与判定结果
- 水表运行状态与异常记录

#### 天气查询工具
获取气象信息辅助判断水量异常是否由天气因素导致。

**查询维度：**
- 温度、湿度、降水量
- 天气类型（晴/雨/雪/高温）
- 历史同期天气对比

#### 日期查询工具
查询日期属性，识别用水行为变化导致的水量波动。

**查询维度：**
- 工作日/周末/节假日
- 季节属性
- 特殊事件日期（如疫情封控、大型活动）

#### MNF检查工具
计算目标时段的夜间最小流量，验证漏损可能性。

**计算方法：**
- 夜间时段定义：通常为凌晨2:00-4:00
- MNF阈值：基于历史同期数据自适应计算
- 输出：MNF值、偏离度、漏损概率评分

## 工作流

### 双时间粒度并行执行机制

MALI系统采用小时级与日级任务并行执行的架构：

1. **小时级任务**：每小时触发一次，聚焦短期瞬时波动检测
2. **日级任务**：每日触发一次，识别长期用水趋势异常

### 完整工作流

```
数据采集 → 数据预处理（缺失值填充/异常值掩码）
    ↓
层次时序预测（HINT + LighT + ADR）
    ↓
预测结果入库（95%置信区间）
    ↓
MALI多智能体推理
    ├─ 数据库查询工具
    ├─ 天气查询工具
    ├─ 日期查询工具
    └─ MNF检查工具
    ↓
投票机制输出最终判定
    ↓
生成可解释性推理报告
    ↓
结果存储与告警通知
```

## 快速开始

### 环境依赖

```bash
pip install numpy pandas scikit-learn torch neuralforecast agentscope pymysql requests
```

### 数据库配置

系统使用MySQL存储水量数据与预测结果，推荐采用主从复制架构实现并发读写。

**核心数据表：**
- `hourly_water_data`：小时级水量实测数据
- `daily_water_data`：日级水量实测数据
- `hourly_predictions`：小时级预测结果与置信区间
- `daily_predictions`：日级预测结果与置信区间
- `leakage_events`：漏损事件记录与推理报告

详细表结构参见 `references/database_schema.md`。

### 配置示例

```python
# config.py示例
CONFIG = {
    'database': {
        'host': 'localhost',
        'port': 3306,
        'user': 'root',
        'password': 'password',
        'database': 'water_dma',
        'charset': 'utf8mb4'
    },
    'prediction': {
        'hourly': {
            'input_length': 168,  # 7天
            'output_length': 24,  # 预测24小时
            'base_model': 'light',
            'reconciliation': 'adr'
        },
        'daily': {
            'input_length': 7,    # 7天
            'output_length': 7,   # 预测7天
            'base_model': 'light',
            'reconciliation': 'adr'
        }
    },
    'mali': {
        'agents': ['qwen', 'doubao', 'deepseek'],
        'voting_threshold': 2,  # 至少2票判定为漏损
        'model_configs': {
            'qwen': {'model': 'qwen-plus', 'temperature': 0.3},
            'doubao': {'model': 'doubao-pro', 'temperature': 0.7},
            'deepseek': {'model': 'deepseek-chat', 'temperature': 0.1}
        }
    },
    'mnf': {
        'start_hour': 2,
        'end_hour': 4,
        'threshold_sigma': 2.0  # 2倍标准差为异常阈值
    }
}
```

## 资源说明

### scripts/
- `hint_prediction.py` - HINT层次时序预测模块
- `adr_reconciliation.py` - ADR自适应层次调和策略
- `virtual_series.py` - 虚拟序列构建算法
- `mnf_checker.py` - 夜间最小流量计算工具
- `mali_system.py` - MALI多智能体系统主程序
- `data_preprocessor.py` - 数据预处理工具

### references/
- `prompt_engineering.md` - 提示词工程详细指南与各智能体系统提示词
- `database_schema.md` - 数据库表结构设计
- `algorithm_details.md` - 核心算法原理与参数说明
- `deployment_guide.md` - 工程部署与运维指南

### assets/
- `system_prompts/` - 各智能体系统提示词模板
- `templates/` - 漏损报告模板
