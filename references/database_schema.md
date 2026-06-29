# 数据库表结构设计 (Database Schema)

## 概述

MALI系统采用MySQL主从复制架构实现并发读写，支持小时级和日级双时间粒度的同步水量评估与漏损识别。本文档详细说明数据库表结构设计、索引策略和数据流转流程。

## 数据库架构

### 主从复制架构

```
                    ┌─────────────┐
                    │   应用层     │
                    └──────┬──────┘
                           │
              ┌────────────┴────────────┐
              ▼                         ▼
        ┌──────────┐             ┌──────────┐
        │  主库     │ ─────────▶ │  从库     │
        │ (写入)   │  异步复制   │ (读取)   │
        └──────────┘             └──────────┘
              ▲                         ▲
              │                         │
         写入操作                    查询操作
         (实时数据)                  (分析查询)
         (预测结果)                  (历史数据)
         (漏损记录)                  (统计报表)
```

### 设计原则

1. **读写分离**：写入主库，查询从库，提升并发性能
2. **双粒度存储**：小时级和日级数据分表存储
3. **时序优化**：针对时间序列查询优化索引
4. **数据分层**：原始数据、清洗数据、预测结果分层存储
5. **审计追踪**：关键操作保留日志，便于追溯

## 核心表结构

### 1. DMA分区信息表 (dma_info)

存储DMA分区的基本信息。

```sql
CREATE TABLE dma_info (
    dma_id VARCHAR(32) NOT NULL COMMENT 'DMA分区ID',
    dma_name VARCHAR(100) NOT NULL COMMENT 'DMA分区名称',
    district VARCHAR(50) COMMENT '所属行政区',
    area DECIMAL(10,2) COMMENT '服务面积(km²)',
    population INT COMMENT '服务人口',
    pipe_length DECIMAL(10,2) COMMENT '管网长度(km)',
    pipe_material VARCHAR(50) COMMENT '主要管材',
    build_year INT COMMENT '建设年份',
    dma_level INT COMMENT 'DMA层级(1/2/3)',
    parent_dma_id VARCHAR(32) COMMENT '上级DMA ID',
    status TINYINT DEFAULT 1 COMMENT '状态(0-停用,1-正常)',
    create_time DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
    update_time DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '更新时间',
    PRIMARY KEY (dma_id),
    INDEX idx_district (district),
    INDEX idx_status (status)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='DMA分区信息表';
```

### 2. 水表信息表 (meter_info)

存储水表的基本信息和配置。

```sql
CREATE TABLE meter_info (
    meter_id VARCHAR(32) NOT NULL COMMENT '水表ID',
    dma_id VARCHAR(32) NOT NULL COMMENT '所属DMA ID',
    meter_name VARCHAR(100) COMMENT '水表名称',
    meter_type VARCHAR(50) COMMENT '水表类型(机械/电子/智能)',
    caliber VARCHAR(20) COMMENT '口径',
    install_location VARCHAR(200) COMMENT '安装位置',
    measure_point VARCHAR(50) COMMENT '监测点类型(QT/QS/QR等)',
    longitude DECIMAL(10,6) COMMENT '经度',
    latitude DECIMAL(10,6) COMMENT '纬度',
    install_date DATE COMMENT '安装日期',
    last_calibration_date DATE COMMENT '上次校准日期',
    status TINYINT DEFAULT 1 COMMENT '状态(0-故障,1-正常,2-停用)',
    create_time DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
    update_time DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '更新时间',
    PRIMARY KEY (meter_id),
    INDEX idx_dma_id (dma_id),
    INDEX idx_measure_point (measure_point),
    INDEX idx_status (status)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='水表信息表';
```

### 3. 小时级水量数据表 (water_flow_hourly)

存储小时级的实测水量数据。

```sql
CREATE TABLE water_flow_hourly (
    id BIGINT AUTO_INCREMENT COMMENT '主键ID',
    dma_id VARCHAR(32) NOT NULL COMMENT 'DMA分区ID',
    meter_id VARCHAR(32) COMMENT '水表ID',
    measure_point VARCHAR(20) NOT NULL COMMENT '监测点类型',
    flow_time DATETIME NOT NULL COMMENT '流量时间(整点)',
    flow_value DECIMAL(12,4) COMMENT '流量值(m³/h)',
    total_flow DECIMAL(14,4) COMMENT '累计流量(m³)',
    pressure DECIMAL(8,4) COMMENT '压力(MPa)',
    data_quality TINYINT DEFAULT 1 COMMENT '数据质量(0-异常,1-正常,2-插补)',
    source VARCHAR(20) COMMENT '数据来源(real_time/manual/imputed)',
    create_time DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
    update_time DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '更新时间',
    PRIMARY KEY (id),
    UNIQUE KEY uk_dma_point_time (dma_id, measure_point, flow_time),
    INDEX idx_dma_time (dma_id, flow_time),
    INDEX idx_meter_time (meter_id, flow_time),
    INDEX idx_quality (data_quality)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='小时级水量数据表';
```

### 4. 日级水量数据表 (water_flow_daily)

存储日级的聚合水量数据。

```sql
CREATE TABLE water_flow_daily (
    id BIGINT AUTO_INCREMENT COMMENT '主键ID',
    dma_id VARCHAR(32) NOT NULL COMMENT 'DMA分区ID',
    measure_point VARCHAR(20) NOT NULL COMMENT '监测点类型',
    flow_date DATE NOT NULL COMMENT '流量日期',
    daily_total DECIMAL(12,4) COMMENT '日总用水量(m³)',
    daily_avg DECIMAL(10,4) COMMENT '日平均流量(m³/h)',
    daily_max DECIMAL(10,4) COMMENT '日最大流量(m³/h)',
    daily_min DECIMAL(10,4) COMMENT '日最小流量(m³/h)',
    mnf_value DECIMAL(10,4) COMMENT '夜间最小流量(m³/h)',
    mnf_time DATETIME COMMENT 'MNF出现时间',
    data_quality TINYINT DEFAULT 1 COMMENT '数据质量',
    create_time DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
    update_time DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '更新时间',
    PRIMARY KEY (id),
    UNIQUE KEY uk_dma_point_date (dma_id, measure_point, flow_date),
    INDEX idx_dma_date (dma_id, flow_date),
    INDEX idx_date (flow_date)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='日级水量数据表';
```

### 5. 预测结果表 (prediction_results)

存储HINT模型的预测结果。

```sql
CREATE TABLE prediction_results (
    id BIGINT AUTO_INCREMENT COMMENT '主键ID',
    dma_id VARCHAR(32) NOT NULL COMMENT 'DMA分区ID',
    model_version VARCHAR(50) NOT NULL COMMENT '模型版本',
    granularity VARCHAR(10) NOT NULL COMMENT '时间粒度(hourly/daily)',
    predict_time DATETIME NOT NULL COMMENT '预测时间点',
    target_time DATETIME NOT NULL COMMENT '目标时间',
    measure_point VARCHAR(20) NOT NULL COMMENT '监测点类型',
    predicted_mean DECIMAL(12,4) COMMENT '预测均值(m³)',
    predicted_lower DECIMAL(12,4) COMMENT '预测下限(m³,95%CI)',
    predicted_upper DECIMAL(12,4) COMMENT '预测上限(m³,95%CI)',
    predicted_sigma DECIMAL(10,4) COMMENT '预测标准差',
    prediction_horizon INT COMMENT '预测步长',
    is_reconciled TINYINT DEFAULT 0 COMMENT '是否经过调和(0-否,1-是)',
    reconciliation_strategy VARCHAR(30) COMMENT '调和策略',
    create_time DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
    PRIMARY KEY (id),
    INDEX idx_dma_target (dma_id, target_time, granularity),
    INDEX idx_model_version (model_version),
    INDEX idx_predict_time (predict_time)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='预测结果表';
```

### 6. 漏损识别结果表 (leakage_detection_results)

存储MALI系统的漏损识别结果。

```sql
CREATE TABLE leakage_detection_results (
    id BIGINT AUTO_INCREMENT COMMENT '主键ID',
    dma_id VARCHAR(32) NOT NULL COMMENT 'DMA分区ID',
    detection_time DATETIME NOT NULL COMMENT '检测时间',
    granularity VARCHAR(10) NOT NULL COMMENT '时间粒度(hourly/daily)',
    time_range_start DATETIME NOT NULL COMMENT '分析时段开始',
    time_range_end DATETIME NOT NULL COMMENT '分析时段结束',
    final_verdict VARCHAR(20) NOT NULL COMMENT '最终判定(leakage/suspicious/normal/meter_fault)',
    confidence DECIMAL(5,4) COMMENT '综合置信度',
    leakage_probability DECIMAL(5,4) COMMENT '漏损概率',
    priority_level VARCHAR(10) COMMENT '优先级(high/medium/low)',
    votes_json JSON COMMENT '各智能体投票结果',
    reasoning_summary TEXT COMMENT '推理总结',
    recommendations_json JSON COMMENT '处置建议',
    mnf_value DECIMAL(10,4) COMMENT 'MNF值',
    mnf_deviation DECIMAL(8,4) COMMENT 'MNF偏离度(σ)',
    exceed_ratio DECIMAL(5,4) COMMENT '预测区间超出比例',
    is_verified TINYINT DEFAULT 0 COMMENT '是否已现场验证(0-否,1-是)',
    verification_result VARCHAR(20) COMMENT '验证结果',
    verification_time DATETIME COMMENT '验证时间',
    verifier VARCHAR(50) COMMENT '验证人',
    create_time DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
    update_time DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '更新时间',
    PRIMARY KEY (id),
    INDEX idx_dma_time (dma_id, detection_time),
    INDEX idx_verdict (final_verdict),
    INDEX idx_priority (priority_level),
    INDEX idx_verified (is_verified)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='漏损识别结果表';
```

### 7. 智能体响应详情表 (agent_responses)

存储各智能体的详细响应结果。

```sql
CREATE TABLE agent_responses (
    id BIGINT AUTO_INCREMENT COMMENT '主键ID',
    detection_id BIGINT NOT NULL COMMENT '漏损检测结果ID',
    agent_name VARCHAR(50) NOT NULL COMMENT '智能体名称',
    agent_type VARCHAR(20) NOT NULL COMMENT '智能体类型(neutral/aggressive/conservative)',
    verdict VARCHAR(20) NOT NULL COMMENT '判定结果',
    confidence DECIMAL(5,4) COMMENT '置信度',
    reasoning TEXT COMMENT '推理过程',
    tools_used_json JSON COMMENT '使用的工具列表',
    evidence_json JSON COMMENT '证据详情',
    response_time_ms INT COMMENT '响应时间(毫秒)',
    create_time DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
    PRIMARY KEY (id),
    INDEX idx_detection_id (detection_id),
    INDEX idx_agent_name (agent_name)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='智能体响应详情表';
```

### 8. 漏损事件表 (leakage_events)

存储确认的漏损事件信息。

```sql
CREATE TABLE leakage_events (
    id BIGINT AUTO_INCREMENT COMMENT '主键ID',
    event_id VARCHAR(50) NOT NULL COMMENT '事件编号',
    dma_id VARCHAR(32) NOT NULL COMMENT 'DMA分区ID',
    event_type VARCHAR(30) COMMENT '事件类型(pipe_burst/connection_leak/valve_leak等)',
    severity VARCHAR(20) COMMENT '严重程度(general/serious/critical)',
    detect_time DATETIME COMMENT '发现时间',
    confirm_time DATETIME COMMENT '确认时间',
    repair_start_time DATETIME COMMENT '开始维修时间',
    repair_end_time DATETIME COMMENT '维修完成时间',
    location_description VARCHAR(500) COMMENT '位置描述',
    longitude DECIMAL(10,6) COMMENT '经度',
    latitude DECIMAL(10,6) COMMENT '纬度',
    estimated_loss DECIMAL(12,2) COMMENT '估算漏损水量(m³)',
    repair_cost DECIMAL(12,2) COMMENT '维修费用(元)',
    cause VARCHAR(200) COMMENT '漏损原因',
    repair_method VARCHAR(200) COMMENT '维修方法',
    status VARCHAR(20) DEFAULT 'detected' COMMENT '状态(detected/confirmed/repairing/completed)',
    handler VARCHAR(50) COMMENT '处理人',
    remarks TEXT COMMENT '备注',
    create_time DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
    update_time DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '更新时间',
    PRIMARY KEY (id),
    UNIQUE KEY uk_event_id (event_id),
    INDEX idx_dma_time (dma_id, detect_time),
    INDEX idx_status (status),
    INDEX idx_severity (severity)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='漏损事件表';
```

### 9. 天气数据表 (weather_data)

存储天气信息，用于辅助分析。

```sql
CREATE TABLE weather_data (
    id BIGINT AUTO_INCREMENT COMMENT '主键ID',
    station_id VARCHAR(32) NOT NULL COMMENT '气象站ID',
    record_date DATE NOT NULL COMMENT '日期',
    record_hour TINYINT COMMENT '小时(小时级数据)',
    temperature DECIMAL(5,1) COMMENT '温度(°C)',
    humidity DECIMAL(5,1) COMMENT '相对湿度(%)',
    precipitation DECIMAL(8,2) COMMENT '降水量(mm)',
    wind_speed DECIMAL(6,2) COMMENT '风速(m/s)',
    wind_direction VARCHAR(10) COMMENT '风向',
    weather_type VARCHAR(20) COMMENT '天气类型(晴/多云/阴/雨等)',
    pressure DECIMAL(8,2) COMMENT '气压(hPa)',
    create_time DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
    PRIMARY KEY (id),
    UNIQUE KEY uk_station_date_hour (station_id, record_date, record_hour),
    INDEX idx_date (record_date)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='天气数据表';
```

### 10. 节假日表 (holiday_info)

存储节假日信息，用于日期属性判断。

```sql
CREATE TABLE holiday_info (
    id INT AUTO_INCREMENT COMMENT '主键ID',
    holiday_date DATE NOT NULL COMMENT '日期',
    holiday_name VARCHAR(50) COMMENT '节日名称',
    holiday_type VARCHAR(20) COMMENT '类型(legal_holiday/weekend/workday)',
    is_weekend TINYINT COMMENT '是否周末',
    is_holiday TINYINT COMMENT '是否法定节假日',
    is_workday TINYINT COMMENT '是否工作日(包含调休)',
    remark VARCHAR(200) COMMENT '备注',
    create_time DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
    PRIMARY KEY (id),
    UNIQUE KEY uk_holiday_date (holiday_date),
    INDEX idx_type (holiday_type)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='节假日表';
```

### 11. 模型训练记录表 (model_training_records)

存储模型训练的历史记录。

```sql
CREATE TABLE model_training_records (
    id BIGINT AUTO_INCREMENT COMMENT '主键ID',
    model_version VARCHAR(50) NOT NULL COMMENT '模型版本',
    model_type VARCHAR(30) NOT NULL COMMENT '模型类型(light/nhits/tcn等)',
    dma_id VARCHAR(32) COMMENT 'DMA ID(空表示全局模型)',
    granularity VARCHAR(10) COMMENT '时间粒度',
    train_start_date DATE COMMENT '训练数据开始日期',
    train_end_date DATE COMMENT '训练数据结束日期',
    val_start_date DATE COMMENT '验证数据开始日期',
    val_end_date DATE COMMENT '验证数据结束日期',
    train_samples INT COMMENT '训练样本数',
    val_samples INT COMMENT '验证样本数',
    epochs INT COMMENT '训练轮数',
    batch_size INT COMMENT '批次大小',
    learning_rate DECIMAL(10,8) COMMENT '学习率',
    train_loss DECIMAL(10,6) COMMENT '训练损失',
    val_loss DECIMAL(10,6) COMMENT '验证损失',
    val_rmse DECIMAL(10,6) COMMENT '验证RMSE',
    val_r2 DECIMAL(8,6) COMMENT '验证R²',
    val_scrps DECIMAL(10,6) COMMENT '验证sCRPS',
    hyperparameters_json JSON COMMENT '超参数配置',
    status VARCHAR(20) COMMENT '状态(training/completed/failed)',
    training_duration INT COMMENT '训练时长(秒)',
    model_path VARCHAR(500) COMMENT '模型文件路径',
    create_time DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
    PRIMARY KEY (id),
    UNIQUE KEY uk_model_version (model_version),
    INDEX idx_dma_type (dma_id, model_type),
    INDEX idx_status (status)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='模型训练记录表';
```

### 12. 系统日志表 (system_logs)

存储系统运行日志。

```sql
CREATE TABLE system_logs (
    id BIGINT AUTO_INCREMENT COMMENT '主键ID',
    log_time DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '日志时间',
    log_level VARCHAR(10) NOT NULL COMMENT '日志级别(DEBUG/INFO/WARN/ERROR)',
    module VARCHAR(50) COMMENT '模块名称',
    dma_id VARCHAR(32) COMMENT 'DMA ID',
    action VARCHAR(100) COMMENT '操作名称',
    message TEXT COMMENT '日志消息',
    details_json JSON COMMENT '详细信息',
    duration_ms INT COMMENT '耗时(毫秒)',
    operator VARCHAR(50) COMMENT '操作人',
    ip_address VARCHAR(50) COMMENT 'IP地址',
    PRIMARY KEY (id),
    INDEX idx_log_time (log_time),
    INDEX idx_level (log_level),
    INDEX idx_module (module),
    INDEX idx_dma (dma_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='系统日志表';
```

## 数据流转流程

### 1. 实时数据接入流程

```
水表采集 → 数据网关 → 数据清洗 → 写入主库(water_flow_hourly)
                                         ↓
                                    主从复制
                                         ↓
                                    从库(用于查询分析)
```

### 2. 预测任务流程

```
定时触发 → 读取历史数据(从库) → HINT模型预测 → 写入预测结果(主库)
                                         ↓
                                    主从复制
                                         ↓
                              从库(用于漏损识别查询)
```

### 3. 漏损识别流程

```
定时触发 → 读取实测数据(从库) → 读取预测数据(从库) → MALI系统分析
                                                          ↓
                                                    调用工具集
                                                  ┌─────┼─────┐
                                                  ▼     ▼     ▼
                                              数据库  天气  日期
                                              查询   查询   查询
                                                          ↓
                                                  生成识别结果
                                                          ↓
                                                  写入结果表(主库)
```

## 索引优化策略

### 1. 时间序列查询优化

- 所有时序表都以时间字段为核心建立联合索引
- 使用 `(dma_id, time_column)` 联合索引优化按DMA查询
- 时间范围查询利用索引下推优化

### 2. 分区表策略（可选）

对于超大数据量，可考虑按时间分区：

```sql
-- 按月份分区示例
ALTER TABLE water_flow_hourly 
PARTITION BY RANGE (TO_DAYS(flow_time)) (
    PARTITION p202401 VALUES LESS THAN (TO_DAYS('2024-02-01')),
    PARTITION p202402 VALUES LESS THAN (TO_DAYS('2024-03-01')),
    ...
);
```

### 3. 读写分离配置

```yaml
# 应用层配置示例
datasource:
  master:
    url: jdbc:mysql://master-host:3306/water_dma
    username: write_user
  slave:
    url: jdbc:mysql://slave-host:3306/water_dma
    username: read_user
```

## 数据保留策略

| 数据表 | 保留期限 | 归档策略 |
|--------|----------|----------|
| water_flow_hourly | 2年 | 超过2年归档到冷存储 |
| water_flow_daily | 5年 | 超过5年归档到冷存储 |
| prediction_results | 1年 | 超过1年删除或归档 |
| leakage_detection_results | 3年 | 超过3年归档 |
| agent_responses | 1年 | 超过1年删除 |
| system_logs | 6个月 | 超过6个月归档 |

## 数据质量保障

### 1. 数据校验规则

- 流量值非负检查
- 流量值范围校验（根据历史数据确定合理范围）
- 时间连续性检查
- 重复数据检测

### 2. 异常数据处理

- 标记异常数据（data_quality=0）
- 使用周期性插值填充缺失值
- 记录数据修复日志

### 3. 数据质量监控

- 每日数据完整率统计
- 异常数据比例监控
- 数据延迟告警
