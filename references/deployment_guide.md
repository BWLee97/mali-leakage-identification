# 部署与使用指南 (Deployment Guide)

## 概述

本文档详细说明MALI多智能体漏损识别系统的部署步骤、环境配置和使用方法。

## 环境要求

### 硬件要求

| 组件 | 最低配置 | 推荐配置 |
|------|----------|----------|
| CPU | 4核 | 8核以上 |
| 内存 | 8GB | 16GB以上 |
| 硬盘 | 50GB | 200GB以上SSD |
| GPU | 可选 | NVIDIA GPU (CUDA支持) |

### 软件要求

- 操作系统: Linux (推荐Ubuntu 20.04+) / Windows 10+ / macOS
- Python: 3.8 ~ 3.11
- MySQL: 8.0+
- 可选: Docker, Docker Compose

### Python依赖

```
numpy>=1.21.0
pandas>=1.3.0
scikit-learn>=1.0.0
scipy>=1.7.0
pymysql>=1.0.0
sqlalchemy>=1.4.0
python-dotenv>=0.19.0
PyYAML>=6.0
requests>=2.26.0
```

### 可选依赖

```
# 深度学习框架（用于训练LighT等模型）
torch>=1.10.0
neuralforecast>=0.1.0

# 多智能体框架
agentscope>=0.1.0

# 可视化
matplotlib>=3.4.0
plotly>=5.0.0

# 天气API
# 根据使用的天气服务选择对应的SDK
```

## 快速开始

### 1. 安装Skill

将Skill目录复制到您的项目或工作目录中：

```bash
cp -r mali-leakage-identification /path/to/your/project/
```

### 2. 安装依赖

```bash
cd mali-leakage-identification
pip install -r requirements.txt
```

如果没有requirements.txt，可以手动安装核心依赖：

```bash
pip install numpy pandas scikit-learn scipy pymysql sqlalchemy python-dotenv PyYAML requests
```

### 3. 配置环境变量

创建 `.env` 文件：

```bash
cp .env.example .env
```

编辑 `.env` 文件，填入实际配置：

```env
# 数据库配置
DB_HOST=localhost
DB_PORT=3306
DB_NAME=water_dma
DB_USER=your_username
DB_PASSWORD=your_password

# 主从库配置（可选）
DB_MASTER_HOST=localhost
DB_SLAVE_HOST=localhost

# 天气API配置（可选）
WEATHER_API_KEY=your_api_key
WEATHER_API_PROVIDER=hefeng  # 可选: hefeng, openweathermap等

# LLM API配置（可选）
LLM_PROVIDER=openai  # 可选: openai, qwen, doubao, deepseek等
LLM_API_KEY=your_api_key
LLM_BASE_URL=https://api.example.com/v1

# 模型配置
MODEL_VERSION=v1.0.0
MODEL_STORAGE_PATH=./models/

# 系统配置
LOG_LEVEL=INFO
TIMEZONE=Asia/Shanghai
DEFAULT_DMA_ID=DMA_A01
```

### 4. 初始化数据库

导入数据库表结构：

```bash
mysql -u your_username -p water_dma < references/database_schema.sql
```

或者使用Python脚本初始化：

```python
from scripts.database_init import init_database

init_database(config={
    'host': 'localhost',
    'user': 'your_username',
    'password': 'your_password',
    'database': 'water_dma'
})
```

### 5. 验证安装

运行测试脚本验证安装是否成功：

```bash
python scripts/mali_system.py
```

如果看到示例输出，说明安装成功。

## 使用方法

### 基础使用

#### 1. 数据预处理

```python
import pandas as pd
from scripts.data_preprocessor import DataPreprocessor

# 加载数据
df = pd.read_csv('your_data.csv', parse_dates=['timestamp'], index_col='timestamp')

# 初始化预处理器
preprocessor = DataPreprocessor(period=24, moving_avg_window=3)

# 执行预处理
df_processed = preprocessor.preprocess_pipeline(
    df,
    leakage_timestamps=None,  # 如果有已知漏损事件，传入时间戳列表
    do_mask=True,
    do_impute=True,
    do_filter=True
)

# 划分训练测试集
train_df, test_df = preprocessor.train_test_split(df_processed, test_ratio=0.2)
```

#### 2. 构建虚拟序列和层次结构

```python
from scripts.virtual_series import VirtualSeriesBuilder

# 初始化构建器
builder = VirtualSeriesBuilder(moving_avg_window=3)

# 构建小时级层次结构
df_hourly, S_hourly, names_hourly = builder.build_hourly_hierarchy(
    qt=df['QT'],
    qs=df['QS-T'],
    qs_m=df.get('QS-M'),
    qs_h=df.get('QS-H')
)

print("小时级序列:", names_hourly)
print("聚合矩阵形状:", S_hourly.shape)
```

#### 3. 训练预测模型

```python
from scripts.hint_prediction import HINTPredictor

# 初始化预测器
predictor = HINTPredictor(
    base_model='light',  # 可选: light, nhits, tcn, gru, mlp
    input_length=168,    # 输入7天数据
    output_length=24,    # 预测24小时
    hidden_size=128,
    max_epochs=100,
    early_stopping_patience=10
)

# 训练模型
predictor.fit(train_df, series_names=names_hourly)

# 进行预测
input_window = test_df.iloc[:168]  # 取最后168小时作为输入
predictions = predictor.predict(input_window)

print("预测均值:")
print(predictions['mean'].head())
print("\n95%置信区间上限:")
print(predictions['upper'].head())
```

#### 4. 层次调和

```python
from scripts.adr_reconciliation import ADRReconciler

# 初始化调和器
reconciler = ADRReconciler(
    base_strategy='mintrace_wls',  # 基础调和策略
    alpha=0.5,                     # 融合权重
    sigmoid_threshold=0.5          # Sigmoid阈值
)

# 执行ADR调和
reconciled_predictions = predictor.predict_hierarchical(
    input_window,
    S=S_hourly,
    reconciler=reconciler
)

print("调和后预测:")
print(reconciled_predictions['mean'].head())
```

#### 5. MNF检查

```python
from scripts.mnf_checker import MNFChecker

# 初始化检查器
checker = MNFChecker(
    start_hour=2,      # 夜间时段开始
    end_hour=4,        # 夜间时段结束
    threshold_sigma=2.0  # 异常阈值
)

# 检查单日MNF
result = checker.check_mnf_anomaly(
    df['QT'],
    check_date=pd.Timestamp('2024-06-15'),
    history_days=30
)

# 打印报告
print(checker.get_mnf_report(result))
```

#### 6. MALI多智能体漏损识别

```python
from scripts.mali_system import MALISystem

# 初始化MALI系统
mali = MALISystem(
    db_config={
        'host': 'localhost',
        'database': 'water_dma',
        'user': 'your_username',
        'password': 'your_password'
    },
    agents=['qwen', 'doubao', 'deepseek'],  # 三个智能体
    voting_threshold=2  # 至少2票判定为漏损
)

# 执行漏损识别
result = mali.identify_leakage(
    dma_id='DMA_A01',
    time_range='2024-06-15 00:00:00 to 2024-06-15 23:00:00',
    granularity='hourly',
    actual_data=df['QT'],
    prediction_data={
        'mean': predictions['mean']['QT'],
        'lower': predictions['lower']['QT'],
        'upper': predictions['upper']['QT']
    }
)

# 生成报告
report = mali.generate_report(result)
print(report)

# 关键结果
print(f"最终判定: {result.final_verdict.value}")
print(f"漏损概率: {result.leakage_probability:.1%}")
print(f"优先级: {result.priority_level}")
```

### 完整工作流示例

```python
import pandas as pd
from scripts.data_preprocessor import DataPreprocessor
from scripts.virtual_series import VirtualSeriesBuilder
from scripts.hint_prediction import HINTPredictor
from scripts.adr_reconciliation import ADRReconciler
from scripts.mnf_checker import MNFChecker
from scripts.mali_system import MALISystem

# 1. 数据加载和预处理
print("=== 1. 数据预处理 ===")
df = pd.read_csv('water_data.csv', parse_dates=['timestamp'], index_col='timestamp')

preprocessor = DataPreprocessor(period=24)
df_processed = preprocessor.preprocess_pipeline(df)
train_df, test_df = preprocessor.train_test_split(df_processed, test_ratio=0.2)

# 2. 构建层次结构
print("\n=== 2. 构建层次结构 ===")
builder = VirtualSeriesBuilder()
df_hier, S, names = builder.build_hourly_hierarchy(
    qt=train_df['QT'],
    qs=train_df['QS-T']
)

# 3. 训练预测模型
print("\n=== 3. 训练预测模型 ===")
predictor = HINTPredictor(
    input_length=168,
    output_length=24,
    max_epochs=50
)
predictor.fit(train_df, series_names=names)

# 4. 层次调和
print("\n=== 4. 层次调和 ===")
reconciler = ADRReconciler(base_strategy='mintrace_wls')
input_window = test_df.iloc[:168]
predictions = predictor.predict_hierarchical(input_window, S=S, reconciler=reconciler)

# 5. MNF检查
print("\n=== 5. MNF检查 ===")
mnf_checker = MNFChecker()
mnf_result = mnf_checker.check_mnf_anomaly(test_df['QT'], history_days=30)
print(mnf_checker.get_mnf_report(mnf_result))

# 6. MALI漏损识别
print("\n=== 6. MALI漏损识别 ===")
mali = MALISystem()
result = mali.identify_leakage(
    dma_id='DMA_A01',
    time_range='2024-06-15 00:00:00 to 2024-06-15 23:00:00',
    granularity='hourly',
    actual_data=test_df['QT'].iloc[168:192],
    prediction_data=predictions
)

report = mali.generate_report(result)
print(report)
```

## 配置说明

### 配置文件结构

建议使用YAML配置文件管理系统配置：

```yaml
# config.yaml

database:
  host: localhost
  port: 3306
  name: water_dma
  user: username
  password: password
  master:
    host: master-host
  slave:
    host: slave-host

model:
  base_model: light
  input_length: 168
  output_length: 24
  hidden_size: 128
  max_epochs: 100
  early_stopping_patience: 10
  batch_size: 32
  learning_rate: 0.001

reconciliation:
  base_strategy: mintrace_wls
  alpha: 0.5
  sigmoid_threshold: 0.5
  optimize_alpha: true

mali:
  agents:
    - qwen
    - doubao
    - deepseek
  voting_threshold: 2
  llm:
    provider: qwen
    api_key: your-api-key
    base_url: https://dashscope.aliyuncs.com/api/v1

mnf:
  start_hour: 2
  end_hour: 4
  threshold_sigma: 2.0
  min_history_days: 14

system:
  timezone: Asia/Shanghai
  log_level: INFO
  data_retention_days: 730
```

### 加载配置

```python
import yaml

def load_config(config_path='config.yaml'):
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config

config = load_config()
```

## 生产环境部署

### Docker部署（推荐）

#### 1. 创建Dockerfile

```dockerfile
FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["python", "scripts/main.py"]
```

#### 2. 创建docker-compose.yml

```yaml
version: '3.8'

services:
  mysql:
    image: mysql:8.0
    environment:
      MYSQL_ROOT_PASSWORD: root_password
      MYSQL_DATABASE: water_dma
      MYSQL_USER: mali_user
      MYSQL_PASSWORD: mali_password
    volumes:
      - mysql_data:/var/lib/mysql
      - ./references/database_schema.sql:/docker-entrypoint-initdb.d/schema.sql
    ports:
      - "3306:3306"

  mali-system:
    build: .
    depends_on:
      - mysql
    environment:
      - DB_HOST=mysql
      - DB_USER=mali_user
      - DB_PASSWORD=mali_password
      - DB_NAME=water_dma
    volumes:
      - ./models:/app/models
      - ./logs:/app/logs
    restart: unless-stopped

volumes:
  mysql_data:
```

#### 3. 启动服务

```bash
docker-compose up -d
```

### 定时任务配置

使用cron配置定时任务：

```bash
# 编辑crontab
crontab -e

# 添加以下内容
# 每小时执行小时级漏损检测
0 * * * * cd /path/to/mali && python scripts/run_hourly_detection.py >> logs/hourly.log 2>&1

# 每天凌晨3点执行日级漏损检测
0 3 * * * cd /path/to/mali && python scripts/run_daily_detection.py >> logs/daily.log 2>&1

# 每周一凌晨2点重新训练模型
0 2 * * 1 cd /path/to/mali && python scripts/retrain_model.py >> logs/training.log 2>&1
```

## 性能优化建议

### 1. 数据库优化

- 建立合适的索引
- 使用读写分离
- 考虑按时间分区表
- 定期清理历史数据

### 2. 模型推理优化

- 使用GPU加速（如果可用）
- 模型量化和剪枝
- 批量推理
- 结果缓存

### 3. 并发处理

- 使用多进程/多线程
- 异步任务队列（如Celery）
- 分布式部署

## 监控与告警

### 系统监控

- 数据接入延迟
- 模型推理耗时
- 系统资源使用
- 数据库连接数

### 业务监控

- 漏损事件检出率
- 误报率统计
- 现场验证结果反馈
- 模型性能漂移检测

### 告警配置

```python
# 告警级别
ALERT_LEVELS = {
    'critical': '立即通知运维负责人',
    'high': '1小时内响应',
    'medium': '4小时内响应',
    'low': '工作日处理'
}

# 告警渠道
ALERT_CHANNELS = ['email', 'sms', 'webhook', 'dingtalk']
```

## 常见问题

### Q1: 数据缺失严重怎么办？

A: 
- 使用周期性插值填充缺失值
- 检查数据采集设备和传输链路
- 缺失率超过30%时，建议先排查数据质量问题

### Q2: 模型预测效果不好怎么办？

A:
- 检查训练数据质量
- 调整模型超参数
- 增加训练数据量
- 尝试不同的基础模型
- 考虑迁移学习

### Q3: MALI系统误报率高怎么办？

A:
- 调整投票阈值
- 优化各智能体的提示词
- 增加更多的排除因素
- 结合历史数据调整阈值
- 收集误报案例进行微调

### Q4: 如何接入真实的LLM API？

A:
- 在配置中设置LLM API密钥
- 实现对应的LLM调用接口
- 替换当前的规则推理逻辑
- 建议先使用Qwen、Doubao、DeepSeek等国内模型

### Q5: 支持哪些数据库？

A:
- 主要支持MySQL 8.0+
- 理论上支持SQLAlchemy兼容的所有数据库
- 生产环境推荐使用MySQL主从架构

## 技术支持

如遇到问题，可以：
1. 查看日志文件定位问题
2. 检查配置是否正确
3. 参考示例代码
4. 联系技术支持团队

## 更新日志

### v1.0.0 (2024-06-15)
- 初始版本发布
- 实现核心算法模块
- 支持双时间粒度
- 实现MALI多智能体系统
