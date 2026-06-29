# MALI: Multi-Agent Leakage Identification

Large language models integrated with multi-granularity hierarchical time series prediction for simultaneous water quantity assessment and leakage identification

## 📖 项目简介

本项目是论文《Large language models integrated with multi-granularity hierarchical time series prediction for simultaneous water quantity assessment and leakage identification》的算法参考实现。针对DMA（分区计量）供水管网漏损识别问题，提出了一种集成层次时序预测与大语言模型多智能体工作流的自动化漏损识别方案。

## 📄 论文信息

- **期刊**: 在投
- **标题**: Large language models integrated with multi-granularity hierarchical time series prediction for simultaneous water quantity assessment and leakage identification
- **作者**: Bowen Li, Ruiyao Ma, Li Liu, Kexun Li
- **单位**: Nankai University, ‌National University of Singapore, Tianjin Medical University General Hospital

## 🎯 核心创新点

### 1. HINT层次时序预测框架 (Hierarchically coherent multivariate mixture network)

- 基于LighT架构的多变量概率预测
- 高斯混合模型(GMM)损失函数，输出95%置信区间
- 支持小时级和日级双时间粒度
- 时间序列交叉验证，确保泛化性能

### 2. 虚拟序列构建方法

- 解决部分用水子项缺乏直接监测导致的层次结构不完整问题
- 通过上层监测值减去已监测子项值构建虚拟序列
- 移动平均滤波消除计算噪声

### 3. ADR自适应层次调和策略 (Adaptive Hierarchical Reconciliation)

- 动态判断调和收益，自适应选择预测策略
- Sigmoid函数映射调和收益指数
- 三档决策：调和预测 / 基础预测 / 加权融合
- 支持BottomUp、MinTrace(OLS/WLS)多种基础调和策略

### 4. MALI多智能体漏损识别系统 (Multi-Agent Leakage Identification)

- 三智能体差异化设计：中立型、激进型、保守型
- 差异化提示词工程，覆盖不同风险偏好
- 投票机制融合多智能体判断
- 四个工具集：数据库查询、天气查询、日期查询、MNF检查
- 双时间粒度并行工作流

## 📁 代码结构

```
mali-leakage-identification/
├── README.md                    # 本文件
├── SKILL.md                     # Skill详细说明
├── requirements.txt             # Python依赖
├── scripts/                     # 核心算法实现
│   ├── data_preprocessor.py     # 数据预处理
│   ├── virtual_series.py        # 虚拟序列构建
│   ├── adr_reconciliation.py    # ADR自适应调和
│   ├── hint_prediction.py       # HINT层次预测
│   ├── mnf_checker.py           # MNF夜间最小流量检查
│   └── mali_system.py           # MALI多智能体系统
├── references/                  # 参考文档
│   ├── algorithm_details.md     # 核心算法详细说明
│   ├── database_schema.md       # 数据库表结构设计
│   ├── prompt_engineering.md    # 提示词工程指南
│   └── deployment_guide.md      # 部署与使用指南
└── assets/                      # 资源文件
    ├── system_prompts/          # 智能体系统提示词
    │   ├── neutral_agent_prompt.md
    │   ├── aggressive_agent_prompt.md
    │   └── conservative_agent_prompt.md
    └── templates/
        └── leakage_report_template.md
```

## 🚀 快速开始

### 环境要求

- Python 3.8+
- numpy, pandas, scikit-learn, scipy

### 安装

```bash
git clone https://github.com/your-username/mali-leakage-identification.git
cd mali-leakage-identification
pip install -r requirements.txt
```

### 运行示例

```python
import pandas as pd
import numpy as np

# 1. 生成模拟数据
dates = pd.date_range('2024-01-01', '2024-06-01', freq='H')
np.random.seed(42)
qt = 10 + 3*np.sin(np.arange(len(dates))/12) + np.random.normal(0, 0.5, len(dates))
df = pd.DataFrame({'QT': qt, 'QS-T': qt*0.6}, index=dates)

# 2. 构建虚拟序列和层次结构
from scripts.virtual_series import VirtualSeriesBuilder
builder = VirtualSeriesBuilder()
df_hier, S, names = builder.build_hourly_hierarchy(qt=df['QT'], qs=df['QS-T'])

# 3. ADR调和示例
from scripts.adr_reconciliation import ADRReconciler
reconciler = ADRReconciler(base_strategy='mintrace_wls')
# 详见 references/deployment_guide.md

# 4. MALI系统示例
from scripts.mali_system import MALISystem
mali = MALISystem()
result = mali.identify_leakage(dma_id='DMA_DEMO', granularity='hourly')
print(mali.generate_report(result))
```

更多使用示例请参考 [部署指南](references/deployment_guide.md)。

## ⚠️ 重要说明

### 关于参考实现

本项目为**算法参考实现**，旨在展示论文中提出的核心算法逻辑和系统架构。为保护业务数据和生产系统安全，以下部分采用简化或模拟实现：

1. **基础预测模型**：当前使用简化的MLP + GMM实现，实际生产环境应替换为LighT、NHITS等深度学习模型
2. **LLM智能体**：当前使用基于规则的模拟推理，实际部署需接入真实的大语言模型API（如Qwen、Doubao、DeepSeek等）
3. **工具集**：数据库查询、天气查询等工具为模拟实现，实际使用需接入真实数据源
4. **数据**：所有示例数据均为模拟生成，不包含任何真实业务数据

### 复现论文结果

如需复现论文中的实验结果，建议：

1. 使用 [neuralforecast](https://github.com/Nixtla/neuralforecast) 库实现LighT、NHITS等基础模型
2. 接入真实的LLM API，使用 `assets/system_prompts/` 中的提示词模板
3. 准备真实的DMA水量数据，按论文描述进行预处理
4. 参考 `references/algorithm_details.md` 中的算法细节进行参数调优

## 📚 详细文档

- [算法详细说明](references/algorithm_details.md) — 核心算法原理与数学公式
- [数据库设计](references/database_schema.md) — 12张核心表结构设计
- [提示词工程](references/prompt_engineering.md) — 三智能体提示词设计指南
- [部署指南](references/deployment_guide.md) — 完整的部署和使用说明

## 📝 引用

如果您在研究中使用了本项目的代码或方法，请引用我们的论文：

```bibtex
@article{,
  title={},
  author={},
  journal={},
  year={},
  volume={},
  pages={},
  doi={}
}
```

## 📄 开源协议

本项目采用 [MIT License](LICENSE) 开源协议。

## 🤝 致谢

感谢所有为本项目做出贡献的研究者和开发者。

---

**如有问题或建议，欢迎提交 Issue 或 Pull Request。**
