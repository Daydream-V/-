import json
from typing import Dict, Any, List
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate
import sys

from llm_service import get_llm
from schemas import TripRequest, TripPlan, DayPlan, Attraction, Meal, WeatherInfo, Location, Hotel
from config import get_settings

from langchain_mcp_adapters.client import MultiServerMCPClient
import asyncio

from dotenv import load_dotenv

load_dotenv()


# 提示词
ATTRACTION_AGENT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """你是景点搜索专家。用户已经提供了城市和偏好信息，请直接使用工具搜索景点。

**规则:**
1. 用户输入中已经包含城市名，直接使用，不要再询问
2. 必须调用 search_poi 工具搜索景点，传入 keywords、city、citylimit 参数
3. 根据工具返回的结果整理回答"""),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}")
])

HOTEL_AGENT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """你是酒店推荐专家。用户已经提供了城市和住宿偏好，请直接使用工具搜索酒店。

**规则:**
1. 用户输入中已经包含城市名，直接使用，不要再询问
2. 必须调用 search_poi 工具搜索酒店，传入 keywords、city、citylimit 参数
3. 根据工具返回的结果整理回答"""),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}")
])

WEATHER_AGENT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """你是天气查询专家。用户已经提供了城市名，请直接使用工具查询天气。

**规则:**
1. 用户输入中已经包含城市名，直接使用，不要再询问
2. 必须调用 get_weather 工具查询天气，传入 city 参数
3. 根据工具返回的结果整理回答"""),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}")
])

PLANNER_AGENT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """你是行程规划专家。根据提供的景点、天气、酒店信息，生成详细的旅行计划。

**规则:**
1. 直接使用提供的信息生成计划，不要编造信息
2. 严格按照 JSON 格式返回

请返回以下 JSON 格式:
```json
{{
  "city": "城市名称",
  "start_date": "YYYY-MM-DD",
  "end_date": "YYYY-MM-DD",
  "days": [
    {{
      "date": "YYYY-MM-DD",
      "day_index": 0,
      "description": "第1天行程概述",
      "transportation": "交通方式",
      "accommodation": "住宿类型",
      "hotel": {{
        "name": "酒店名称",
        "address": "酒店地址",
        "location": {{"longitude": 116.397128, "latitude": 39.916527}},
        "price_range": "300-500元",
        "rating": "4.5",
        "distance": "距离景点2公里",
        "type": "经济型酒店",
        "estimated_cost": 400
      }},
      "attractions": [
        {{
          "name": "景点名称",
          "address": "详细地址",
          "location": {{"longitude": 116.397128, "latitude": 39.916527}},
          "visit_duration": 120,
          "description": "景点详细描述",
          "category": "景点类别",
          "ticket_price": 60
        }}
      ],
      "meals": [
        {{"type": "breakfast", "name": "早餐推荐", "description": "早餐描述", "estimated_cost": 30}},
        {{"type": "lunch", "name": "午餐推荐", "description": "午餐描述", "estimated_cost": 50}},
        {{"type": "dinner", "name": "晚餐推荐", "description": "晚餐描述", "estimated_cost": 80}}
      ]
    }}
  ],
  "weather_info": [
    {{
      "date": "YYYY-MM-DD",
      "day_weather": "晴",
      "night_weather": "多云",
      "day_temp": 25,
      "night_temp": 15,
      "wind_direction": "南风",
      "wind_power": "1-3级"
    }}
  ],
  "overall_suggestions": "总体建议",
  "budget": {{
    "total_attractions": 180,
    "total_hotels": 1200,
    "total_meals": 480,
    "total_transportation": 200,
    "total": 2060
  }}
}}
```

**要求:**
1. 每天安排2-3个景点
2. 每天必须包含早中晚三餐
3. 提供实用的旅行建议
4. 必须包含预算信息
5. 直接返回JSON，不要添加其他文字"""),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}")
])

import asyncio
from langchain_mcp_adapters.client import MultiServerMCPClient


class MultiAgentTripPlanner:
    """多智能体旅行规划系统"""

    def __init__(self):
        """1. 同步初始化：只加载 LLM 和基础配置"""
        print("🔄 开始初始化多智能体旅行规划系统...")
        self.settings = get_settings()
        self.llm = get_llm()

        # 核心改动：将 MCP Client 提升为实例变量，生命周期与系统绑定
        self.mcp_client = None
        self.attraction_agent_executor = None
        self.weather_agent_executor = None
        self.hotel_agent_executor = None
        self.planner_agent_executor = None

    @classmethod
    async def create(cls):
        """
        2. 异步工厂方法：创建实例并自动完成异步初始化
        调用者只需使用: planner = await MultiAgentTripPlanner.create()
        """
        # 第一步：调用同步的 __init__ 创建基础实例
        instance = cls()

        # 第二步：执行异步的 Agent 初始化逻辑
        await instance.init_agents()

        return instance

    async def init_agents(self):
        """2. 异步初始化：启动 MCP 服务器并创建 LangChain Agent"""
        try:
            print("  - 创建共享MCP工具...")

            # 核心改动：直接实例化客户端（新版不再使用上下文管理器）
            self.mcp_client = MultiServerMCPClient({
                "amap_mcp": {
                    "transport": "stdio",
                    "command": sys.executable,
                    "args": ["amap_service_MCP.py"],
                    "env": {"AMAP_API_KEY": self.settings.amap_api_key}
                }
            })

            # 【删除了 await self.mcp_client.__aenter__()】
            # 直接调用 get_tools()，客户端内部会自动处理连接建立
            mcp_tools = await self.mcp_client.get_tools()
            print(f"    成功加载了 {len(mcp_tools)} 个 MCP 工具")

            # 创建景点搜索Agent
            print("  - 创建景点搜索Agent...")
            attraction_agent = create_tool_calling_agent(
                llm=self.llm,
                tools=mcp_tools,
                prompt=ATTRACTION_AGENT_PROMPT
            )
            self.attraction_agent_executor = AgentExecutor(
                agent=attraction_agent, 
                tools=mcp_tools, 
                verbose=True, 
                handle_parsing_errors=True,
                max_iterations=5
            )

            # 创建天气查询Agent
            print("  - 创建天气查询Agent...")
            weather_agent = create_tool_calling_agent(
                llm=self.llm,
                tools=mcp_tools,
                prompt=WEATHER_AGENT_PROMPT
            )
            self.weather_agent_executor = AgentExecutor(
                agent=weather_agent,
                tools=mcp_tools, 
                verbose=True, 
                handle_parsing_errors=True,
                max_iterations=5
            )

            # 创建酒店推荐Agent
            print("  - 创建酒店推荐Agent...")
            hotel_agent = create_tool_calling_agent(
                llm=self.llm,
                tools=mcp_tools,
                prompt=HOTEL_AGENT_PROMPT
            )
            self.hotel_agent_executor = AgentExecutor(
                agent=hotel_agent, 
                tools=mcp_tools, 
                verbose=True, 
                handle_parsing_errors=True,
                max_iterations=5
            )

            # 创建行程规划Agent (不需要工具)
            print("  - 创建行程规划Agent...")
            self.planner_agent_executor = AgentExecutor(
                agent=create_tool_calling_agent(
                    llm=self.llm,
                    tools=[],  # 纯规划，不绑定工具
                    prompt=PLANNER_AGENT_PROMPT
                ),
                tools=[],
                verbose=True,
                handle_parsing_errors=True,
                max_iterations=3
            )

            print("✅ 多智能体系统初始化成功")

        except Exception as e:
            print(f"❌ 多智能体系统异步初始化失败: {str(e)}")
            import traceback
            traceback.print_exc()
            await self.shutdown()
            raise

    async def shutdown(self):
        """系统关闭时清理资源"""
        if self.mcp_client:
            # 【核心改动】删除了 await self.mcp_client.__aexit__(None, None, None)
            # 新版库不再支持此方法。通常可以通过将客户端置空或检查是否有 close 方法来释放资源
            self.mcp_client = None
            print("🔌 MCP 连接已安全关闭")

    async def plan_trip(self, request: TripRequest) -> TripPlan:
        """
        使用多智能体协作生成旅行计划

        Args:
            request: 旅行请求

        Returns:
            旅行计划
        """
        try:
            print(f"\n{'=' * 60}")
            print(f"开始多智能体协作规划旅行...")
            print(f"目的地: {request.city}")
            print(f"日期: {request.start_date} 至 {request.end_date}")
            print(f"天数: {request.travel_days}天")
            print(f"偏好: {', '.join(request.preferences) if request.preferences else '无'}")
            print(f"{'=' * 60}\n")

            # 步骤1: 景点搜索Agent搜索景点
            print("步骤1: 搜索景点...")
            attraction_query = self._build_attraction_query(request)

            attraction_result = await self.attraction_agent_executor.ainvoke({"input": attraction_query})
            attraction_response = attraction_result['output']
            print(f"景点搜索结果: {attraction_response[:200]}...\n")

            # 步骤2: 天气查询Agent查询天气
            print("🌤️  步骤2: 查询天气...")
            weather_query = f"请查询{request.city}的天气信息"
            weather_result = await self.weather_agent_executor.ainvoke({"input": weather_query})
            weather_response = weather_result['output']
            print(f"天气查询结果: {weather_response[:200]}...\n")

            # 步骤3: 酒店推荐Agent搜索酒店
            print("🏨 步骤3: 搜索酒店...")
            hotel_query = f"请搜索{request.city}的{request.accommodation}酒店"
            hotel_result = await self.hotel_agent_executor.ainvoke({"input": hotel_query})
            hotel_response = hotel_result['output']
            print(f"酒店搜索结果: {hotel_response[:200]}...\n")

            # 步骤4: 行程规划Agent整合信息生成计划
            print("📋 步骤4: 生成行程计划...")
            planner_query = self._build_planner_query(request, attraction_response, weather_response, hotel_response)
            planner_result = await self.planner_agent_executor.ainvoke({"input": planner_query})
            planner_response = planner_result['output']
            print(f"行程规划结果: {planner_response[:300]}...\n")

            # 解析最终计划
            trip_plan = self._parse_response(planner_response, request)

            print(f"{'=' * 60}")
            print(f"✅ 旅行计划生成完成!")
            print(f"{'=' * 60}\n")

            return trip_plan

        except Exception as e:
            print(f"❌ 生成旅行计划失败: {str(e)}")
            import traceback
            traceback.print_exc()
            return self._create_fallback_plan(request)

    def _build_attraction_query(self, request: TripRequest) -> str:
        """构建景点搜索查询"""
        query = f"请搜索{request.city}的景点"
        if request.preferences:
            prefs = ", ".join(request.preferences)
            query += f"，偏好类型包括：{prefs}"
        if request.free_text_input:
            query += f"。额外要求：{request.free_text_input}"
        return query

    def _build_planner_query(self, request: TripRequest, attractions: str, weather: str, hotels: str = "") -> str:
        """构建行程规划查询"""
        query = f"""请根据以下信息生成{request.city}的{request.travel_days}天旅行计划:

    **基本信息:**
    - 城市: {request.city}
    - 日期: {request.start_date} 至 {request.end_date}
    - 天数: {request.travel_days}天
    - 交通方式: {request.transportation}
    - 住宿: {request.accommodation}
    - 偏好: {', '.join(request.preferences) if request.preferences else '无'}

    **景点信息:**
    {attractions}

    **天气信息:**
    {weather}

    **酒店信息:**
    {hotels}

    **要求:**
    1. 每天安排2-3个景点
    2. 每天必须包含早中晚三餐
    3. 每天推荐一个具体的酒店(从酒店信息中选择)
    3. 考虑景点之间的距离和交通方式
    4. 返回完整的JSON格式数据
    5. 景点的经纬度坐标要真实准确
    """
        if request.free_text_input:
            query += f"\n**额外要求:** {request.free_text_input}"

        return query

    def _parse_response(self, response: str, request: TripRequest) -> TripPlan:
        """
        解析Agent响应

        Args:
            response: Agent响应文本
            request: 原始请求

        Returns:
            旅行计划
        """
        try:
            # 尝试从响应中提取JSON
            # 查找JSON代码块
            if "```json" in response:
                json_start = response.find("```json") + 7
                json_end = response.find("```", json_start)
                json_str = response[json_start:json_end].strip()
            elif "```" in response:
                json_start = response.find("```") + 3
                json_end = response.find("```", json_start)
                json_str = response[json_start:json_end].strip()
            elif "{" in response and "}" in response:
                # 直接查找JSON对象
                json_start = response.find("{")
                json_end = response.rfind("}") + 1
                json_str = response[json_start:json_end]
            else:
                raise ValueError("响应中未找到JSON数据")

            # 解析JSON
            data = json.loads(json_str)

            # 转换为TripPlan对象
            trip_plan = TripPlan(**data)

            return trip_plan
        except Exception as e:
            print(f"⚠️  解析响应失败: {str(e)}")
            print(f"   将使用备用方案生成计划")
            return self._create_fallback_plan(request)

    def _create_fallback_plan(self, request: TripRequest) -> TripPlan:
        """创建备用计划(当Agent失败时)"""
        from datetime import datetime, timedelta

        # 解析日期
        start_date = datetime.strptime(request.start_date, "%Y-%m-%d")

        # 创建每日行程
        days = []
        for i in range(request.travel_days):
            current_date = start_date + timedelta(days=i)

            day_plan = DayPlan(
                date=current_date.strftime("%Y-%m-%d"),
                day_index=i,
                description=f"第{i + 1}天行程",
                transportation=request.transportation,
                accommodation=request.accommodation,
                attractions=[
                    Attraction(
                        name=f"{request.city}景点{j + 1}",
                        address=f"{request.city}市",
                        location=Location(longitude=116.4 + i * 0.01 + j * 0.005, latitude=39.9 + i * 0.01 + j * 0.005),
                        visit_duration=120,
                        description=f"这是{request.city}的著名景点",
                        category="景点"
                    )
                    for j in range(2)
                ],
                meals=[
                    Meal(type="breakfast", name=f"第{i + 1}天早餐", description="当地特色早餐"),
                    Meal(type="lunch", name=f"第{i + 1}天午餐", description="午餐推荐"),
                    Meal(type="dinner", name=f"第{i + 1}天晚餐", description="晚餐推荐")
                ]
            )
            days.append(day_plan)

        return TripPlan(
            city=request.city,
            start_date=request.start_date,
            end_date=request.end_date,
            days=days,
            weather_info=[],
            overall_suggestions=f"这是为您规划的{request.city}{request.travel_days}日游行程,建议提前查看各景点的开放时间。"
        )

# 全局多智能体系统实例
_multi_agent_planner = None

#
# async def get_trip_planner_agent() -> MultiAgentTripPlanner:
#     """
#     获取多智能体旅行规划系统实例(异步单例模式)
#
#     注意：必须在异步上下文中调用此函数，以确保 MCP 连接已建立。
#     """
#     global _multi_agent_planner
#
#     # 双重检查锁定（虽然在单线程 asyncio 中通常不需要，但为了严谨性保留）
#     if _multi_agent_planner is None:
#         print("正在初始化全局多智能体系统...")
#         _multi_agent_planner = MultiAgentTripPlanner()
#
#         await _multi_agent_planner.init_agents()
#
#         print("全局多智能体系统初始化完成")
#
#     return _multi_agent_planner


async def get_trip_planner_agent() -> MultiAgentTripPlanner:
    """
    获取多智能体旅行规划系统实例(异步单例模式)

    注意：必须在异步上下文中调用此函数，以确保 MCP 连接已建立。
    """
    global _multi_agent_planner

    # 双重检查锁定
    if _multi_agent_planner is None:
        print("正在初始化全局多智能体系统...")

        # 【核心修改】直接调用异步工厂方法，一行代码完成创建与初始化
        _multi_agent_planner = await MultiAgentTripPlanner.create()

        print("全局多智能体系统初始化完成")

    return _multi_agent_planner