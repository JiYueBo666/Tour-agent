from pydantic import SecretStr
from app.config import get_settings
from langchain_openai import ChatOpenAI
from langchain_core.tools import BaseTool
from langchain.agents import create_agent


class Agent:
    """
    Agent = ChatOpenAI + tools + system_prompt, 用 LangGraph 的 ReAct 循环处理 tool calling

    用法:
        agent = Agent("景点搜索专家", system_prompt)
        agent.add_mcp_tools(amap_connection)   # 一键挂 MCP 工具
        result = await agent.run("搜索北京的景点")
    """

    def __init__(self, name: str, system_prompt: str):
        setting = get_settings()
        self.name = name
        self.system_prompt = system_prompt
        self.llm = ChatOpenAI(
            model=setting.openai_model,
            base_url=setting.openai_base_url,
            api_key=SecretStr(setting.openai_api_key),
        )
        self.tools: list[BaseTool] = []
        self._graph = None  # 编译后的 agent graph，惰性构建

    def add_tool(self, tool: BaseTool):
        self.tools.append(tool)

    def add_tools(self, tools: list[BaseTool]):
        for t in tools:
            self.tools.append(t)

    async def run(self, query: str) -> str:
        """执行 Agent 的 ReAct 循环（LLM ↔ Tool Calling），返回最终回复文本"""
        if self._graph is None:
            self._graph = create_agent(
                model=self.llm,
                tools=self.tools,
                system_prompt=self.system_prompt,
            )
        result = await self._graph.ainvoke({"messages": [("user", query)]})
        return result["messages"][-1].content
