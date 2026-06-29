#!/usr/bin/env python3
"""
MALI多智能体漏损识别系统 (Multi-Agent Leakage Identification)

功能：
- 三智能体协作系统（中立/激进/保守）
- 差异化提示词工程
- 工具调用能力（数据库、天气、日期、MNF）
- 投票机制输出最终结果
- 可解释性推理报告生成

论文方法：
基于AgentScope框架构建MALI系统，通过差异化提示词赋予各智能体不同决策倾向：
- Qwen（中立）：平衡漏检与误报，负责最终总结
- Doubao（激进）：优先降低漏检风险，提高异常敏感度
- DeepSeek（保守）：优先降低误报风险，仅在证据充分时判定漏损

相同输入数据同步分发至三个智能体，各智能体独立调用工具进行推理并讨论，
最终基于投票机制输出漏损识别结果。
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
from enum import Enum
import json
from datetime import datetime, timedelta


class AgentType(Enum):
    """智能体类型枚举"""
    NEUTRAL = 'neutral'  # 中立
    AGGRESSIVE = 'aggressive'  # 激进
    CONSERVATIVE = 'conservative'  # 保守


class LeakageVerdict(Enum):
    """漏损判定结果"""
    LEAKAGE = 'leakage'  # 确认漏损
    SUSPICIOUS = 'suspicious'  # 疑似漏损
    NORMAL = 'normal'  # 正常
    METER_FAULT = 'meter_fault'  # 水表故障
    UNKNOWN = 'unknown'  # 未知


@dataclass
class AgentResponse:
    """智能体响应"""
    agent_name: str
    agent_type: AgentType
    verdict: LeakageVerdict
    confidence: float  # 0-1
    reasoning: str
    tools_used: List[str] = field(default_factory=list)
    evidence: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MALIResult:
    """MALI系统最终结果"""
    final_verdict: LeakageVerdict
    confidence: float
    votes: Dict[str, LeakageVerdict]
    reasoning_summary: str
    detailed_responses: List[AgentResponse]
    leakage_probability: float
    priority_level: str  # high/medium/low
    recommendations: List[str]
    timestamp: datetime


class ToolSet:
    """MALI系统工具集"""

    def __init__(self, db_config: Optional[Dict] = None,
                 weather_api_key: Optional[str] = None,
                 mnf_checker=None):
        """
        初始化工具集

        Args:
            db_config: 数据库配置
            weather_api_key: 天气API密钥
            mnf_checker: MNF检查器实例
        """
        self.db_config = db_config
        self.weather_api_key = weather_api_key
        self.mnf_checker = mnf_checker
        self.tool_descriptions = self._get_tool_descriptions()

    def _get_tool_descriptions(self) -> Dict[str, str]:
        """获取工具描述"""
        return {
            'query_database': """
数据库查询工具：从数据库检索历史水量、预测水量区间、历史漏损判断等信息。
参数：
- dma_id: DMA分区ID
- time_range: 时间范围，格式 'YYYY-MM-DD HH:MM:SS to YYYY-MM-DD HH:MM:SS'
- data_type: 数据类型，可选 'actual'（实测）、'prediction'（预测）、'leakage_history'（历史漏损）
返回：对应的数据记录
""",
            'query_weather': """
天气查询工具：获取气象信息辅助判断水量异常是否由天气因素导致。
参数：
- location: 地点名称或经纬度
- date: 查询日期，格式 'YYYY-MM-DD'
返回：温度、湿度、降水量、天气类型等信息
""",
            'query_date': """
日期查询工具：查询日期属性，识别用水行为变化导致的水量波动。
参数：
- date: 查询日期，格式 'YYYY-MM-DD'
返回：工作日/周末/节假日、季节属性、特殊事件等信息
""",
            'check_mnf': """
MNF检查工具：计算目标时段的夜间最小流量，验证漏损可能性。
参数：
- dma_id: DMA分区ID
- date: 查询日期，格式 'YYYY-MM-DD'
- history_days: 历史对比天数
返回：MNF值、历史均值、偏离度、漏损概率评分
"""
        }

    def query_database(self, dma_id: str, time_range: str,
                       data_type: str = 'actual') -> Dict:
        """
        数据库查询工具（模拟实现）

        实际应用中应连接真实数据库
        """
        # 模拟数据库查询结果
        result = {
            'dma_id': dma_id,
            'time_range': time_range,
            'data_type': data_type,
            'records': []
        }

        # 解析时间范围
        try:
            start_str, end_str = time_range.split(' to ')
            start = pd.to_datetime(start_str)
            end = pd.to_datetime(end_str)
        except:
            return {'error': '时间范围格式错误'}

        # 生成模拟数据
        n_hours = int((end - start).total_seconds() / 3600)
        dates = pd.date_range(start, periods=n_hours, freq='h')

        if data_type == 'actual':
            # 模拟实测水量
            base_flow = 10 + 3 * np.sin(2 * np.pi * dates.hour / 24)
            noise = np.random.normal(0, 0.5, n_hours)
            values = base_flow + noise
            result['records'] = [
                {'timestamp': d.strftime('%Y-%m-%d %H:%M:%S'), 'value': float(v)}
                for d, v in zip(dates, values)
            ]
        elif data_type == 'prediction':
            # 模拟预测值和置信区间
            base_flow = 10 + 3 * np.sin(2 * np.pi * dates.hour / 24)
            mean = base_flow
            lower = mean - 1.5
            upper = mean + 1.5
            result['records'] = [
                {
                    'timestamp': d.strftime('%Y-%m-%d %H:%M:%S'),
                    'predicted_mean': float(m),
                    'predicted_lower': float(l),
                    'predicted_upper': float(u)
                }
                for d, m, l, u in zip(dates, mean, lower, upper)
            ]
        elif data_type == 'leakage_history':
            # 模拟历史漏损记录
            result['records'] = [
                {
                    'date': (start - timedelta(days=i)).strftime('%Y-%m-%d'),
                    'is_leakage': False,
                    'confidence': 0.1
                }
                for i in range(30)
            ]

        return result

    def query_weather(self, location: str, date: str) -> Dict:
        """
        天气查询工具（模拟实现）

        实际应用中应调用真实天气API
        """
        # 模拟天气数据
        try:
            date_obj = pd.to_datetime(date)
        except:
            date_obj = pd.Timestamp.now()

        # 模拟季节性天气
        month = date_obj.month
        if month in [12, 1, 2]:
            weather_type = '晴'
            temp = 5 + np.random.normal(0, 3)
        elif month in [3, 4, 5]:
            weather_type = '多云'
            temp = 15 + np.random.normal(0, 5)
        elif month in [6, 7, 8]:
            weather_type = '晴'
            temp = 28 + np.random.normal(0, 4)
        else:
            weather_type = '阴'
            temp = 18 + np.random.normal(0, 4)

        return {
            'location': location,
            'date': date,
            'weather_type': weather_type,
            'temperature': round(float(temp), 1),
            'humidity': round(float(50 + np.random.normal(0, 20)), 1),
            'precipitation': round(float(max(0, np.random.normal(0, 2))), 2),
            'wind_speed': round(float(2 + np.random.normal(0, 1)), 1)
        }

    def query_date(self, date: str) -> Dict:
        """
        日期查询工具

        Args:
            date: 日期字符串

        Returns:
            日期属性信息
        """
        try:
            date_obj = pd.to_datetime(date)
        except:
            return {'error': '日期格式错误'}

        # 判断工作日/周末
        is_weekend = date_obj.dayofweek >= 5

        # 判断季节
        month = date_obj.month
        if month in [3, 4, 5]:
            season = '春季'
        elif month in [6, 7, 8]:
            season = '夏季'
        elif month in [9, 10, 11]:
            season = '秋季'
        else:
            season = '冬季'

        # 判断是否为节假日（简化版，实际应使用节假日库）
        holidays = [
            '01-01',  # 元旦
            '05-01',  # 劳动节
            '10-01',  # 国庆节
        ]
        is_holiday = date_obj.strftime('%m-%d') in holidays

        # 特殊日期标记
        special_events = []
        if date_obj.month == 12 and date_obj.day == 31:
            special_events.append('跨年夜')
        if date_obj.month == 2 and date_obj.day == 14:
            special_events.append('情人节')

        return {
            'date': date,
            'weekday': date_obj.day_name(),
            'is_weekend': is_weekend,
            'is_holiday': is_holiday,
            'season': season,
            'day_of_week': date_obj.dayofweek,
            'day_of_year': date_obj.dayofyear,
            'special_events': special_events
        }

    def check_mnf(self, dma_id: str, date: str, history_days: int = 30) -> Dict:
        """
        MNF检查工具

        Args:
            dma_id: DMA分区ID
            date: 查询日期
            history_days: 历史对比天数

        Returns:
            MNF分析结果
        """
        if self.mnf_checker is None:
            # 如果没有传入MNF检查器，返回模拟结果
            return {
                'dma_id': dma_id,
                'date': date,
                'mnf_value': 5.2,
                'historical_mean': 4.0,
                'historical_std': 0.5,
                'deviation': 2.4,
                'threshold': 5.0,
                'is_anomaly': True,
                'leakage_probability': 0.75,
                'night_period': [2, 4]
            }

        # 实际使用MNF检查器
        # 这里需要真实数据，简化处理
        return {
            'dma_id': dma_id,
            'date': date,
            'mnf_value': 5.2,
            'historical_mean': 4.0,
            'historical_std': 0.5,
            'deviation': 2.4,
            'threshold': 5.0,
            'is_anomaly': True,
            'leakage_probability': 0.75
        }


class LLMAgent:
    """LLM智能体基类"""

    def __init__(self, name: str, agent_type: AgentType,
                 system_prompt: str, tools: ToolSet):
        """
        初始化智能体

        Args:
            name: 智能体名称
            agent_type: 智能体类型
            system_prompt: 系统提示词
            tools: 工具集
        """
        self.name = name
        self.agent_type = agent_type
        self.system_prompt = system_prompt
        self.tools = tools
        self.conversation_history = []

    def analyze(self, input_data: Dict) -> AgentResponse:
        """
        分析输入数据并给出漏损判定

        简化实现：基于规则的推理，实际应调用LLM API

        Args:
            input_data: 输入数据，包含水量数据、预测区间等

        Returns:
            AgentResponse
        """
        # 提取关键信息
        dma_id = input_data.get('dma_id', 'unknown')
        date = input_data.get('date', '')
        actual_data = input_data.get('actual_data', pd.Series())
        prediction_lower = input_data.get('prediction_lower', pd.Series())
        prediction_upper = input_data.get('prediction_upper', pd.Series())

        tools_used = []
        evidence = {}

        # 步骤1: 检查预测区间偏离
        if len(actual_data) > 0 and len(prediction_upper) > 0:
            # 计算超出预测上限的比例
            actual_values = actual_data.values if isinstance(actual_data, pd.Series) else np.array(actual_data)
            upper_values = prediction_upper.values if isinstance(prediction_upper, pd.Series) else np.array(prediction_upper)

            # 对齐长度
            min_len = min(len(actual_values), len(upper_values))
            actual_values = actual_values[:min_len]
            upper_values = upper_values[:min_len]

            exceed_ratio = np.mean(actual_values > upper_values)
            evidence['prediction_exceed_ratio'] = float(exceed_ratio)
        else:
            exceed_ratio = 0.0
            evidence['prediction_exceed_ratio'] = 0.0

        # 步骤2: 查询日期属性
        date_info = self.tools.query_date(date)
        tools_used.append('query_date')
        evidence['date_info'] = date_info

        # 步骤3: 查询天气
        weather_info = self.tools.query_weather('天津', date)
        tools_used.append('query_weather')
        evidence['weather'] = weather_info

        # 步骤4: 检查MNF
        mnf_result = self.tools.check_mnf(dma_id, date)
        tools_used.append('check_mnf')
        evidence['mnf'] = mnf_result

        # 根据智能体类型调整判定阈值
        if self.agent_type == AgentType.AGGRESSIVE:
            # 激进：阈值低，容易判定为漏损
            leak_threshold = 0.3
            suspicious_threshold = 0.2
        elif self.agent_type == AgentType.CONSERVATIVE:
            # 保守：阈值高，不容易判定为漏损
            leak_threshold = 0.7
            suspicious_threshold = 0.5
        else:
            # 中立：平衡
            leak_threshold = 0.5
            suspicious_threshold = 0.3

        # 计算综合漏损分数
        leak_score = 0.0

        # 预测区间偏离权重
        leak_score += exceed_ratio * 0.4

        # MNF异常权重
        if mnf_result.get('is_anomaly', False):
            leak_score += mnf_result.get('leakage_probability', 0.5) * 0.4

        # 天气因素（雨天可能导致用水量变化，但通常不会导致夜间流量显著增加）
        if weather_info.get('precipitation', 0) > 10:
            leak_score -= 0.1  # 雨天可能有其他因素，降低置信度

        # 周末/节假日因素（用水模式可能不同）
        if date_info.get('is_weekend', False) or date_info.get('is_holiday', False):
            leak_score -= 0.05  # 周末用水模式不同，需要更多证据

        leak_score = max(0.0, min(1.0, leak_score))

        # 判定结果
        if leak_score >= leak_threshold:
            verdict = LeakageVerdict.LEAKAGE
            confidence = leak_score
        elif leak_score >= suspicious_threshold:
            verdict = LeakageVerdict.SUSPICIOUS
            confidence = leak_score
        else:
            verdict = LeakageVerdict.NORMAL
            confidence = 1 - leak_score

        # 生成推理文本
        reasoning = self._generate_reasoning(verdict, confidence, evidence)

        return AgentResponse(
            agent_name=self.name,
            agent_type=self.agent_type,
            verdict=verdict,
            confidence=confidence,
            reasoning=reasoning,
            tools_used=tools_used,
            evidence=evidence
        )

    def _generate_reasoning(self, verdict: LeakageVerdict, confidence: float,
                            evidence: Dict) -> str:
        """生成推理文本"""
        if self.agent_type == AgentType.AGGRESSIVE:
            style = "【激进模式】优先降低漏检风险，对异常信号敏感度高。"
        elif self.agent_type == AgentType.CONSERVATIVE:
            style = "【保守模式】优先降低误报风险，仅在证据充分时判定漏损。"
        else:
            style = "【中立模式】平衡漏检与误报风险，综合多源信息判断。"

        mnf_info = evidence.get('mnf', {})
        weather = evidence.get('weather', {})
        date_info = evidence.get('date_info', {})
        exceed_ratio = evidence.get('prediction_exceed_ratio', 0)

        reasoning = f"""{style}

分析依据：
1. 预测区间偏离: {exceed_ratio:.1%} 的时段实测值超出预测上限
2. MNF分析: MNF值 {mnf_info.get('mnf_value', 'N/A')}，
   历史均值 {mnf_info.get('historical_mean', 'N/A')}，
   偏离度 {mnf_info.get('deviation', 'N/A')}σ，
   {'异常' if mnf_info.get('is_anomaly', False) else '正常'}
3. 天气: {weather.get('weather_type', 'N/A')}，
   温度 {weather.get('temperature', 'N/A')}°C，
   降水 {weather.get('precipitation', 'N/A')}mm
4. 日期属性: {date_info.get('weekday', 'N/A')}，
   {'周末' if date_info.get('is_weekend', False) else '工作日'}，
   {date_info.get('season', 'N/A')}

判定结果: {verdict.value}
置信度: {confidence:.1%}
"""

        if verdict == LeakageVerdict.LEAKAGE:
            reasoning += "\n建议: 立即安排现场巡检，重点检查夜间流量异常区域。"
        elif verdict == LeakageVerdict.SUSPICIOUS:
            reasoning += "\n建议: 持续关注后续数据变化，若异常持续则安排巡检。"
        else:
            reasoning += "\n建议: 继续常规监测，暂无需特殊处理。"

        return reasoning.strip()


class MALISystem:
    """MALI多智能体漏损识别系统"""

    def __init__(self,
                 db_config: Optional[Dict] = None,
                 weather_api_key: Optional[str] = None,
                 agents: Optional[List[str]] = None,
                 voting_threshold: int = 2):
        """
        初始化MALI系统

        Args:
            db_config: 数据库配置
            weather_api_key: 天气API密钥
            agents: 智能体列表，默认 ['qwen', 'doubao', 'deepseek']
            voting_threshold: 投票阈值，至少多少票判定为漏损
        """
        if agents is None:
            agents = ['qwen', 'doubao', 'deepseek']

        self.voting_threshold = voting_threshold

        # 初始化工具集
        self.tools = ToolSet(db_config=db_config, weather_api_key=weather_api_key)

        # 初始化智能体
        self.agents = {}
        agent_configs = {
            'qwen': {
                'name': 'Qwen',
                'type': AgentType.NEUTRAL,
                'prompt': self._get_neutral_prompt()
            },
            'doubao': {
                'name': 'Doubao',
                'type': AgentType.AGGRESSIVE,
                'prompt': self._get_aggressive_prompt()
            },
            'deepseek': {
                'name': 'DeepSeek',
                'type': AgentType.CONSERVATIVE,
                'prompt': self._get_conservative_prompt()
            }
        }

        for agent_id in agents:
            if agent_id in agent_configs:
                config = agent_configs[agent_id]
                self.agents[agent_id] = LLMAgent(
                    name=config['name'],
                    agent_type=config['type'],
                    system_prompt=config['prompt'],
                    tools=self.tools
                )

    def _get_neutral_prompt(self) -> str:
        """中立智能体系统提示词"""
        return """你是一名专业的供水管网漏损检测专家，采用中立审慎的判断风格。

你的任务是基于多源数据综合判断DMA分区是否存在漏损。你需要平衡漏检风险和误报风险，
既不能放过真实漏损，也不能频繁误报增加运维负担。

分析时请综合考虑以下因素：
1. 实测水量与预测区间的偏离程度
2. 夜间最小流量(MNF)的异常情况
3. 天气因素对用水量的影响
4. 日期属性（工作日/周末/节假日）导致的用水模式变化
5. 历史漏损记录

输出要求：
- 明确给出判定结果：leakage / suspicious / normal / meter_fault
- 给出0-1之间的置信度
- 详细说明推理依据，引用具体数据
- 给出可操作的建议
"""

    def _get_aggressive_prompt(self) -> str:
        """激进智能体系统提示词"""
        return """你是一名供水管网漏损检测专家，采用激进的判断风格。

你的首要目标是降低漏检风险，宁可误报也不能放过任何可能的漏损。
你对异常信号的敏感度很高，只要有一定证据表明可能存在漏损，就应该发出预警。

分析时请重点关注：
1. 任何超出预测区间的异常信号，即使只是轻微超出
2. MNF的任何升高趋势，即使未达到统计显著
3. 任何可能暗示漏损的细微迹象

输出要求：
- 明确给出判定结果：leakage / suspicious / normal / meter_fault
- 给出0-1之间的置信度
- 强调潜在风险，建议尽早排查
- 即使证据不充分，也倾向于发出预警
"""

    def _get_conservative_prompt(self) -> str:
        """保守智能体系统提示词"""
        return """你是一名供水管网漏损检测专家，采用保守的判断风格。

你的首要目标是降低误报风险，只有在证据充分时才判定为漏损。
你需要排除天气、节假日、用水行为变化等各种干扰因素，
确保每一次预警都有充分的依据。

分析时请严格要求：
1. 必须有多个独立证据指向漏损
2. 必须排除天气、日期等外部因素的影响
3. 异常必须达到统计显著水平
4. 必须与历史数据进行充分对比

输出要求：
- 明确给出判定结果：leakage / suspicious / normal / meter_fault
- 给出0-1之间的置信度
- 详细说明排除了哪些干扰因素
- 只有在非常确定时才判定为漏损
"""

    def identify_leakage(self,
                         dma_id: str,
                         time_range: str,
                         granularity: str = 'hourly',
                         actual_data: Optional[pd.Series] = None,
                         prediction_data: Optional[Dict] = None) -> MALIResult:
        """
        执行漏损识别

        Args:
            dma_id: DMA分区ID
            time_range: 时间范围
            granularity: 时间粒度，'hourly'或'daily'
            actual_data: 实测数据
            prediction_data: 预测数据，包含mean, lower, upper

        Returns:
            MALIResult对象
        """
        # 解析日期
        try:
            start_str, end_str = time_range.split(' to ')
            check_date = pd.to_datetime(end_str).strftime('%Y-%m-%d')
        except:
            check_date = pd.Timestamp.now().strftime('%Y-%m-%d')

        # 准备输入数据
        input_data = {
            'dma_id': dma_id,
            'date': check_date,
            'time_range': time_range,
            'granularity': granularity,
            'actual_data': actual_data if actual_data is not None else pd.Series(),
            'prediction_lower': prediction_data.get('lower', pd.Series()) if prediction_data else pd.Series(),
            'prediction_upper': prediction_data.get('upper', pd.Series()) if prediction_data else pd.Series(),
            'prediction_mean': prediction_data.get('mean', pd.Series()) if prediction_data else pd.Series(),
        }

        # 各智能体独立分析
        responses = []
        for agent_id, agent in self.agents.items():
            response = agent.analyze(input_data)
            responses.append(response)

        # 投票机制
        votes = {}
        leakage_count = 0
        suspicious_count = 0

        for resp in responses:
            votes[resp.agent_name] = resp.verdict
            if resp.verdict == LeakageVerdict.LEAKAGE:
                leakage_count += 1
            elif resp.verdict == LeakageVerdict.SUSPICIOUS:
                suspicious_count += 1

        # 最终判定
        if leakage_count >= self.voting_threshold:
            final_verdict = LeakageVerdict.LEAKAGE
            priority_level = 'high'
        elif leakage_count >= 1 or suspicious_count >= 2:
            final_verdict = LeakageVerdict.SUSPICIOUS
            priority_level = 'medium'
        else:
            final_verdict = LeakageVerdict.NORMAL
            priority_level = 'low'

        # 计算综合置信度
        confidences = [r.confidence for r in responses]
        avg_confidence = np.mean(confidences)

        # 计算漏损概率
        leakage_probs = []
        for r in responses:
            if r.verdict == LeakageVerdict.LEAKAGE:
                leakage_probs.append(r.confidence)
            elif r.verdict == LeakageVerdict.SUSPICIOUS:
                leakage_probs.append(r.confidence * 0.5)
            else:
                leakage_probs.append((1 - r.confidence) * 0.1)

        leakage_probability = float(np.mean(leakage_probs))

        # 生成总结（由中立智能体负责）
        reasoning_summary = self._generate_summary(responses, final_verdict, leakage_probability)

        # 生成建议
        recommendations = self._generate_recommendations(final_verdict, priority_level, responses)

        return MALIResult(
            final_verdict=final_verdict,
            confidence=avg_confidence,
            votes={k: v.value for k, v in votes.items()},
            reasoning_summary=reasoning_summary,
            detailed_responses=responses,
            leakage_probability=leakage_probability,
            priority_level=priority_level,
            recommendations=recommendations,
            timestamp=datetime.now()
        )

    def _generate_summary(self, responses: List[AgentResponse],
                          final_verdict: LeakageVerdict,
                          leakage_probability: float) -> str:
        """生成推理总结"""
        summary = f"""MALI多智能体漏损识别报告
{'='*50}

最终判定: {final_verdict.value}
漏损概率: {leakage_probability:.1%}

各智能体投票结果:
"""
        for resp in responses:
            type_label = {
                AgentType.NEUTRAL: '中立',
                AgentType.AGGRESSIVE: '激进',
                AgentType.CONSERVATIVE: '保守'
            }.get(resp.agent_type, '未知')

            summary += f"  {resp.agent_name} ({type_label}): {resp.verdict.value} (置信度 {resp.confidence:.1%})\n"

        summary += f"""
核心依据:
"""

        # 提取共同的关键证据
        all_evidence = []
        for resp in responses:
            if 'mnf' in resp.evidence:
                mnf = resp.evidence['mnf']
                if mnf.get('is_anomaly', False):
                    all_evidence.append(f"夜间最小流量(MNF)异常，偏离度 {mnf.get('deviation', 'N/A')}σ")
                    break

        for resp in responses:
            exceed = resp.evidence.get('prediction_exceed_ratio', 0)
            if exceed > 0.2:
                all_evidence.append(f"{exceed:.1%} 的时段实测值超出预测置信区间")
                break

        if not all_evidence:
            all_evidence.append("各项指标均在正常范围内")

        for i, ev in enumerate(all_evidence, 1):
            summary += f"  {i}. {ev}\n"

        return summary.strip()

    def _generate_recommendations(self, verdict: LeakageVerdict,
                                  priority: str,
                                  responses: List[AgentResponse]) -> List[str]:
        """生成建议列表"""
        recommendations = []

        if verdict == LeakageVerdict.LEAKAGE:
            recommendations.append("立即安排运维人员赴现场进行漏点排查")
            recommendations.append("重点检查夜间流量异常显著的管段区域")
            recommendations.append("排查前确认相关阀门状态，准备必要的抢修设备")
            recommendations.append("修复后进行压力测试，确认漏损已消除")
        elif verdict == LeakageVerdict.SUSPICIOUS:
            recommendations.append("持续关注该DMA的水量数据变化趋势")
            recommendations.append("若异常持续超过24小时，安排现场排查")
            recommendations.append("检查水表运行状态，排除计量异常可能")
            recommendations.append("增加数据采样频率，密切监测夜间流量")
        else:
            recommendations.append("继续按常规频率进行监测")
            recommendations.append("定期校准水表，确保计量准确")
            recommendations.append("关注天气变化对用水量的影响")

        return recommendations

    def generate_report(self, result: MALIResult, format: str = 'text') -> str:
        """
        生成完整的漏损识别报告

        Args:
            result: MALI识别结果
            format: 报告格式，'text'或'json'

        Returns:
            报告内容
        """
        if format == 'json':
            report = {
                'timestamp': result.timestamp.isoformat(),
                'final_verdict': result.final_verdict.value,
                'confidence': result.confidence,
                'leakage_probability': result.leakage_probability,
                'priority_level': result.priority_level,
                'votes': result.votes,
                'recommendations': result.recommendations,
                'reasoning_summary': result.reasoning_summary
            }
            return json.dumps(report, ensure_ascii=False, indent=2)

        # 文本格式
        report = f"""
╔══════════════════════════════════════════════════════════════╗
║           MALI 多智能体漏损识别系统 - 分析报告                ║
╚══════════════════════════════════════════════════════════════╝

生成时间: {result.timestamp.strftime('%Y-%m-%d %H:%M:%S')}

【最终判定】
  结果: {result.final_verdict.value}
  优先级: {result.priority_level.upper()}
  漏损概率: {result.leakage_probability:.1%}
  综合置信度: {result.confidence:.1%}

【智能体投票】
"""
        for agent_name, vote in result.votes.items():
            report += f"  • {agent_name}: {vote}\n"

        report += f"""
【推理总结】
{result.reasoning_summary}

【处置建议】
"""
        for i, rec in enumerate(result.recommendations, 1):
            report += f"  {i}. {rec}\n"

        report += f"""
【详细分析】
"""
        for resp in result.detailed_responses:
            report += f"\n--- {resp.agent_name} ({resp.agent_type.value}) ---\n"
            report += f"判定: {resp.verdict.value}\n"
            report += f"置信度: {resp.confidence:.1%}\n"
            report += f"使用工具: {', '.join(resp.tools_used)}\n"
            report += f"\n推理过程:\n{resp.reasoning}\n"

        report += """
═══════════════════════════════════════════════════════════════
  本报告由MALI多智能体系统自动生成，仅供参考
  实际处置请结合现场勘查结果综合判断
═══════════════════════════════════════════════════════════════
"""

        return report.strip()


def main():
    """示例用法"""
    print("="*60)
    print("MALI 多智能体漏损识别系统 - 演示")
    print("="*60)

    # 初始化MALI系统
    mali = MALISystem(
        db_config={'host': 'localhost', 'database': 'water_dma'},
        agents=['qwen', 'doubao', 'deepseek'],
        voting_threshold=2
    )

    print(f"\n已加载智能体: {list(mali.agents.keys())}")
    print(f"投票阈值: {mali.voting_threshold} 票判定为漏损")

    # 模拟输入数据
    dma_id = 'DMA_A01'
    time_range = '2024-06-15 00:00:00 to 2024-06-15 23:00:00'

    print(f"\n分析对象: {dma_id}")
    print(f"时间范围: {time_range}")
    print(f"时间粒度: 小时级")

    # 执行漏损识别
    print("\n正在分析，请稍候...\n")
    result = mali.identify_leakage(
        dma_id=dma_id,
        time_range=time_range,
        granularity='hourly'
    )

    # 生成报告
    report = mali.generate_report(result)
    print(report)

    # 输出关键指标
    print("\n" + "="*60)
    print("关键指标摘要")
    print("="*60)
    print(f"最终判定: {result.final_verdict.value}")
    print(f"漏损概率: {result.leakage_probability:.1%}")
    print(f"优先级: {result.priority_level}")
    print(f"建议数量: {len(result.recommendations)}")


if __name__ == "__main__":
    main()
