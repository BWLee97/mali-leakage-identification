# MALI漏损识别报告模板

## 报告头信息

```
╔══════════════════════════════════════════════════════════════╗
║           MALI 多智能体漏损识别系统 - 分析报告                ║
╚══════════════════════════════════════════════════════════════╝

报告编号: {report_id}
生成时间: {timestamp}
DMA分区: {dma_id} ({dma_name})
分析时段: {time_range}
时间粒度: {granularity}
分析人员: MALI系统自动生成
```

---

## 一、最终判定

```
【最终判定】
  结果: {final_verdict}
  优先级: {priority_level}
  漏损概率: {leakage_probability:.1%}
  综合置信度: {confidence:.1%}
```

### 判定结果说明

| 判定结果 | 含义 | 建议响应时间 |
|---------|------|-------------|
| leakage | 确认漏损 | 立即响应（2小时内） |
| suspicious | 疑似漏损 | 关注响应（24小时内） |
| normal | 正常 | 常规监测 |
| meter_fault | 水表故障 | 安排检修 |

---

## 二、智能体投票结果

```
【智能体投票】
```

| 智能体 | 类型 | 判定结果 | 置信度 |
|--------|------|----------|--------|
| Qwen | 中立 | {qwen_verdict} | {qwen_confidence:.1%} |
| Doubao | 激进 | {doubao_verdict} | {doubao_confidence:.1%} |
| DeepSeek | 保守 | {deepseek_verdict} | {deepseek_confidence:.1%} |

### 投票规则说明

- **leakage**: 至少2票判定为leakage
- **suspicious**: 至少1票leakage 或 至少2票suspicious
- **normal**: 其他情况

---

## 三、核心证据

### 3.1 预测区间偏离分析

```
【预测区间偏离分析】
  超出上限时段比例: {exceed_ratio:.1%}
  超出下限时段比例: {below_ratio:.1%}
  平均超出幅度: {avg_excess:.2f} m³
  最大超出幅度: {max_excess:.2f} m³
  主要偏离时段: {deviation_periods}
```

### 3.2 夜间最小流量(MNF)分析

```
【MNF分析】
  当日MNF: {mnf_value:.2f} m³/h
  出现时间: {mnf_time}
  历史均值: {mnf_historical_mean:.2f} m³/h
  历史标准差: {mnf_historical_std:.2f} m³/h
  偏离度: {mnf_deviation:.2f} σ
  异常阈值: {mnf_threshold:.2f} m³/h (均值 + 2σ)
  异常判定: {mnf_is_anomaly}
  漏损概率评分: {mnf_leakage_prob:.1%}
```

### 3.3 天气因素分析

```
【天气信息】
  天气类型: {weather_type}
  温度: {temperature}°C
  湿度: {humidity}%
  降水量: {precipitation} mm
  风速: {wind_speed} m/s
  对用水量影响评估: {weather_impact}
```

### 3.4 日期属性分析

```
【日期属性】
  星期: {weekday}
  是否周末: {is_weekend}
  是否节假日: {is_holiday}
  季节: {season}
  对用水模式影响评估: {date_impact}
```

---

## 四、推理总结

{reasoning_summary}

---

## 五、处置建议

```
【处置建议】
```

1. {recommendation_1}
2. {recommendation_2}
3. {recommendation_3}
4. {recommendation_4}

### 优先级说明

- **HIGH (高优先级)**: 立即安排现场排查，2小时内响应
- **MEDIUM (中优先级)**: 持续关注数据变化，24小时内决定是否排查
- **LOW (低优先级)**: 按常规频率监测，无需特殊处理

---

## 六、详细分析

### 6.1 Qwen（中立智能体）

```
判定: {qwen_verdict}
置信度: {qwen_confidence:.1%}
使用工具: {qwen_tools}

推理过程:
{qwen_reasoning}
```

### 6.2 Doubao（激进智能体）

```
判定: {doubao_verdict}
置信度: {doubao_confidence:.1%}
风险等级: {doubao_risk_level}
使用工具: {doubao_tools}

预警信号:
- {doubao_warning_1}
- {doubao_warning_2}
- ...

推理过程:
{doubao_reasoning}
```

### 6.3 DeepSeek（保守智能体）

```
判定: {deepseek_verdict}
置信度: {deepseek_confidence:.1%}
证据强度: {deepseek_evidence_strength}
使用工具: {deepseek_tools}

已排除因素:
- {deepseek_excluded_1}
- {deepseek_excluded_2}
- ...

剩余不确定性:
{deepseek_uncertainty}

推理过程:
{deepseek_reasoning}
```

---

## 七、历史对比

### 7.1 近期趋势

```
【近期MNF趋势】
  7天平均: {mnf_7d_avg:.2f} m³/h
  30天平均: {mnf_30d_avg:.2f} m³/h
  变化趋势: {mnf_trend}
  趋势显著性: {trend_significance}
```

### 7.2 历史漏损记录

| 日期 | 判定结果 | 置信度 | 现场验证 | 备注 |
|------|----------|--------|----------|------|
| {date_1} | {verdict_1} | {confidence_1} | {verified_1} | {remark_1} |
| {date_2} | {verdict_2} | {confidence_2} | {verified_2} | {remark_2} |
| ... | ... | ... | ... | ... |

---

## 八、附录

### 8.1 数据质量说明

- 数据完整率: {data_completeness:.1%}
- 异常数据比例: {anomaly_data_ratio:.1%}
- 数据来源: {data_source}

### 8.2 模型信息

- 预测模型版本: {model_version}
- 基础模型: {base_model}
- 调和策略: {reconciliation_strategy}
- 置信水平: {confidence_level}

### 8.3 系统信息

- MALI系统版本: {mali_version}
- 智能体配置: {agent_config}
- 投票阈值: {voting_threshold}

---

```
═══════════════════════════════════════════════════════════════
  本报告由MALI多智能体系统自动生成，仅供参考
  实际处置请结合现场勘查结果综合判断
  如有疑问，请联系系统管理员
═══════════════════════════════════════════════════════════════
```

---

## 报告版本

| 版本 | 日期 | 修改内容 | 修改人 |
|------|------|----------|--------|
| v1.0 | 2024-06-15 | 初始版本 | MALI系统 |
