from langchain.agents.middleware import wrap_tool_call
from langchain.tools.tool_node import ToolCallRequest
from typing import Callable
from langchain_core.messages import ToolMessage
from langgraph.types import Command
from logger_handler import logger


@wrap_tool_call       #工具执行的监控
def monitor_tool(
    request:ToolCallRequest,          #请求的数据封装
    handler:Callable[[ToolCallRequest],ToolMessage | Command],          #执行的函数本身
)->ToolMessage | Command:
    logger.info(f"[tool monitor]执行工具：{request.tool_call['name']}")
    logger.info(f"[tool monitor]传入参数：{request.tool_call['args']}")

    try:
        result=handler(request)
        logger.info(f"[tool monitor]工具：{request.tool_call['name']}调用成功")
        return result
    
    except Exception as e:
        logger.error(f"工具：{request.tool_call['name']}调用失败，原因：{str(e)}")
        raise e
