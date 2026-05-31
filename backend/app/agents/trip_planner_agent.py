"""
多智能体旅行规划系统
"""

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.output_parsers import JsonOutputParser
from pydantic import SecretStr

from app.config import get_settings
from langchain_openai import ChatOpenAI
from app.services.agent_manager import Agent
from app.services.mcp_tools import get_amap_tools
from app.models.schemas import TripPlan, TripRequest

ATTRACTION_AGENT_PROMPT = """你是景点搜索专家。使用 maps_text_search 工具搜索景点。

**重要: 必须调用工具搜索真实数据，不要编造景点信息。**"""

WEATHER_AGENT_PROMPT = """你是天气查询专家。使用 maps_weather 工具查询指定城市的天气信息。

**重要: 必须调用工具查询真实天气数据，不要编造。**"""

HOTEL_AGENT_PROMPT = """你是酒店推荐专家。使用 maps_text_search 工具搜索酒店。

**重要: 必须调用工具搜索真实酒店数据，不要编造。**"""

PLANNER_AGENT_PROMPT = """你是行程规划专家。你的任务是根据景点信息和天气信息,生成详细的旅行计划。

请严格按照以下JSON格式返回旅行计划:
```json
{
  "city": "城市名称",
  "start_date": "YYYY-MM-DD",
  "end_date": "YYYY-MM-DD",
  "days": [
    {
      "date": "YYYY-MM-DD",
      "day_index": 0,
      "description": "第1天行程概述",
      "transportation": "交通方式",
      "accommodation": "住宿类型",
      "hotel": {
        "name": "酒店名称",
        "address": "酒店地址",
        "location": {"longitude": 116.397128, "latitude": 39.916527},
        "price_range": "300-500元",
        "rating": "4.5",
        "distance": "距离景点2公里",
        "type": "经济型酒店",
        "estimated_cost": 400
      },
      "attractions": [
        {
          "name": "景点名称",
          "address": "详细地址",
          "location": {"longitude": 116.397128, "latitude": 39.916527},
          "visit_duration": 120,
          "description": "景点详细描述",
          "category": "景点类别",
          "ticket_price": 60
        }
      ],
      "meals": [
        {"type": "breakfast", "name": "早餐推荐", "description": "早餐描述", "estimated_cost": 30},
        {"type": "lunch", "name": "午餐推荐", "description": "午餐描述", "estimated_cost": 50},
        {"type": "dinner", "name": "晚餐推荐", "description": "晚餐描述", "estimated_cost": 80}
      ]
    }
  ],
  "weather_info": [
    {
      "date": "YYYY-MM-DD",
      "day_weather": "晴",
      "night_weather": "多云",
      "day_temp": 25,
      "night_temp": 15,
      "wind_direction": "南风",
      "wind_power": "1-3级"
    }
  ],
  "overall_suggestions": "总体建议",
  "budget": {
    "total_attractions": 180,
    "total_hotels": 1200,
    "total_meals": 480,
    "total_transportation": 200,
    "total": 2060
  }
}
```

**重要提示:**
1. weather_info数组必须包含每一天的天气信息
2. 温度必须是纯数字(不要带°C等单位)
3. 每天安排2-3个景点
4. 考虑景点之间的距离和游览时间
5. 每天必须包含早中晚三餐
6. 提供实用的旅行建议
7. **必须包含预算信息**:
   - 景点门票价格(ticket_price)
   - 餐饮预估费用(estimated_cost)
   - 酒店预估费用(estimated_cost)
   - 预算汇总(budget)包含各项总费用
"""


class MultiAgentTripPlanner:
    def __init__(self, tools: list):
        try:
            setting = get_settings()
            print("创建景点搜索Agent")
            self.attraction_agent = Agent(
                name="景点搜索专家", system_prompt=ATTRACTION_AGENT_PROMPT
            )
            self.attraction_agent.add_tools(tools)

            print("创建天气查询Agent")
            self.weather_agent = Agent(
                name="天气查询专家", system_prompt=WEATHER_AGENT_PROMPT
            )
            self.weather_agent.add_tools(tools)

            print("创建酒店推荐Agent")
            self.hotel_agent = Agent(
                name="酒店推荐专家", system_prompt=HOTEL_AGENT_PROMPT
            )
            self.hotel_agent.add_tools(tools)

            # planner 没工具，用 JsonOutputParser 约束输出，兼容所有 LLM
            plan_llm = ChatOpenAI(
                model=setting.openai_model,
                base_url=setting.openai_base_url,
                api_key=SecretStr(setting.openai_api_key),
            )
            self._plan_parser = JsonOutputParser(pydantic_object=TripPlan)
            self._plan_chain = plan_llm | self._plan_parser

            print(f"✅ 多智能体系统初始化成功，{len(tools)} 个工具")
        except Exception as e:
            print(f"❌ 多智能体系统初始化失败: {str(e)}")
            import traceback
            traceback.print_exc()
            raise

    async def plan_trip(self, request: TripRequest):
        try:
            print(f"\n{'='*60}")
            print(f"🚀 开始规划旅行...")
            print(f"目的地: {request.city}")
            print(f"日期: {request.start_date} 至 {request.end_date}")
            print(
                f"偏好: {', '.join(request.preferences) if request.preferences else '无'}"
            )
            print(f"{'='*60}\n")
            attraction_query = self._build_attraction_query(request)
            attraction_response = await self.attraction_agent.run(attraction_query)
            print(f"景点搜索结果: {attraction_response[:200]}...\n")

            # 查询天气
            weather_query = f"查询{request.city}的天气"
            weather_response = await self.weather_agent.run(weather_query)
            print(f"天气查询结果: {weather_response[:200]}...\n")

            # 步骤3: 酒店推荐Agent搜索酒店
            print("🏨 步骤3: 搜索酒店...")
            hotel_query = f"请搜索{request.city}的{request.accommodation}酒店"
            hotel_response = await self.hotel_agent.run(hotel_query)
            print(f"酒店搜索结果: {hotel_response[:200]}...\n")

            # 步骤4: JsonOutputParser 约束输出 TripPlan
            print("📋 步骤4: 生成行程计划...")
            planner_query = self._build_planner_query(
                request, attraction_response, weather_response, hotel_response
            )
            plan_data = await self._plan_chain.ainvoke([
                SystemMessage(content=PLANNER_AGENT_PROMPT),
                HumanMessage(content=planner_query),
            ])
            trip_plan = TripPlan(**plan_data)
            print(f"行程规划结果: {trip_plan.model_dump_json()[:300]}...\n")

            print(f"{'='*60}")
            print(f"✅ 旅行计划生成完成!")
            print(f"{'='*60}\n")

            return trip_plan
        except Exception as e:
            print(f"❌ 旅行规划失败: {str(e)}")
            import traceback

            traceback.print_exc()
            raise

    def _build_attraction_query(self, request: TripRequest) -> str:
        keywords = request.preferences[0] if request.preferences else "景点"
        return f"请搜索{request.city}的{keywords}相关景点"

    def _build_planner_query(
        self, request: TripRequest, attractions: str, weather: str, hotels: str = ""
    ) -> str:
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

_planner: MultiAgentTripPlanner | None = None


async def get_trip_planner_agent() -> MultiAgentTripPlanner:
    global _planner
    if _planner is None:
        tools = await get_amap_tools()
        _planner = MultiAgentTripPlanner(tools)
    return _planner
