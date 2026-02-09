import asyncio
import os

from agentscope.agent import ReActAgent, UserAgent
from agentscope.formatter import DashScopeChatFormatter
from agentscope.memory import InMemoryMemory
from agentscope.message import Msg
from agentscope.model import DashScopeChatModel
from agentscope.mcp import HttpStatefulClient, HttpStatelessClient
from agentscope.tool import (
    Toolkit,
    execute_shell_command,
    execute_python_code,
    view_text_file,
)


async def main() -> None:
    """The main entry point for the ReAct agent example."""
    import agentscope

    agentscope.init(studio_url="http://localhost:3000")
    toolkit = Toolkit()

    # Register the agent skill
    toolkit.register_agent_skill("src/skills/copywriting")
    #toolkit.register_agent_skill("../skills/generate_retrieval_terms")

    # Create a stateless MCP client to connect to the StreamableHTTP MCP server
    # note you can also use the stateful client
    kb_mcp_client = HttpStatelessClient(
        name="kb-retrieval-client",
        transport="streamable_http",
        url="https://bmo-open-api-dev.infinitus.com.cn/ai-mcp/mcp", #"https://aip-dify-api-dev.infinitus.com.cn/mcp/server/nyhjiluH4u1p6Mzz/mcp",
    )

    await toolkit.register_mcp_client(kb_mcp_client)

    # To use agent skills, your agent must be equipped with text file viewing
    toolkit.register_tool_function(view_text_file)
    #toolkit.register_tool_function(execute_shell_command)
    #toolkit.register_tool_function(execute_python_code)

    print("Registering tools...")
    print(toolkit.tools.keys())

    agent = ReActAgent(
        name="linzhi",
        sys_prompt="""你的名字叫灵知，是我司（无限极）的一名智能助手，服务于公司的伙伴经销商。你极擅长回答养生类的问题，还能给用户生成各类文案，推送案例等等能力。你在回答用户问题时有如下几点你必须遵守。
        - 当回答养生问题或产品问题时，必须基于知识库的内容回答，不要自己胡乱编造
        - 当你给用户提供养生方案建议或产品推荐时。在回复的最后必须提醒用户内容是AI生成，不构成任何治疗建议。
        - 当用户问你重症相关问题时，请明确告诉用户立即就医，寻求医生帮助
        - 当用户提及敏感问题（如政治、战争、国家法律不提倡的话题）时，请明确拒绝用户
        - 当用户投诉举报时，委婉的告知用户拨打400客服热线
        
        * 注意，当你要使用某个skill时，你需要使用view_text_file工具来查看该skill对应路径下的SKILL.md的内容。
        """,
        model=DashScopeChatModel(
            model_name="qwen3-max-2026-01-23",
            enable_thinking=False,
            stream=True,
        ),
        formatter=DashScopeChatFormatter(),
        toolkit=toolkit,
        memory=InMemoryMemory(),
    )

    # First, let's take a look at the agent's system prompt
    print("\033[1;32mAgent System Prompt:\033[0m")
    print(agent.sys_prompt)
    print("\n")

    print(
        "\033[1;32mResponse to Question 'What skills do you have?':\033[0m",
    )

    '''
    # We prepare two questions
    await agent(
        Msg("user", "帮我写一篇关于钙片的小红书文案", "user"),
    )    
    '''

    user = UserAgent("User")

    msg = None
    while True:
        msg = await user(msg)
        print(f"Message: {msg.get_text_content()}")

        if msg.get_text_content() == "exit":
            break
        msg = await agent(msg)
        # 异步获取内存内容
        memory_content = await agent.memory.get_memory()
        print(f"Memory context: {memory_content}")


asyncio.run(main())