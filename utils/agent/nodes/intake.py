"""输入归一化：本轮图片 / QQ 图片追问先转成文字描述，追加进用户消息"""

import time

from langchain_core.messages import HumanMessage
from langgraph.runtime import Runtime

from agent.events import emit
from agent.state import AgentContext, AgentState
from config_handler import agent_conf
from logger_handler import logger
from vision_utils import describe_image_source

IMAGE_FOLLOWUP_WINDOW = agent_conf.get("qq_image_followup_window", 300)
PLACEHOLDER_TEXTS = {"（发送了图片）", "（发送了附件）"}


def _append_image_desc(message: HumanMessage, descriptions: list[str]) -> HumanMessage:
    block = "\n\n".join(f"> 图片描述：{d}" for d in descriptions)
    content = message.content if isinstance(message.content, str) else ""
    new_content = f"{content}\n\n{block}" if content else block
    return message.model_copy(update={"content": new_content})


def intake_node(state: AgentState, runtime: Runtime[AgentContext]) -> dict:
    messages = state.get("messages") or []
    if not messages or not isinstance(messages[-1], HumanMessage):
        return {}
    last = messages[-1]

    ctx = runtime.context or {}
    user_text = (last.additional_kwargs or {}).get("display") or ""
    if user_text in PLACEHOLDER_TEXTS:
        user_text = ""

    pending = state.get("pending_images") or []
    if pending:
        emit(runtime, f"图片识别：正在识别 {len(pending)} 张图片…")
        descriptions = []
        for source in pending:
            try:
                descriptions.append(describe_image_source(source, user_text))
            except Exception as e:
                logger.warning(f"[intake] 图片识别失败（{source}）：{e}")
        emit(runtime, f"图片识别完成：成功 {len(descriptions)}/{len(pending)} 张")
        updates: dict = {"pending_images": []}
        if descriptions:
            updates["messages"] = [_append_image_desc(last, descriptions)]
            updates["last_image"] = {"source": pending[-1], "ts": time.time()}
        return updates

    # 手机QQ图文不能同发：发图后追问窗内的文字，连同上一张图一起重新理解（窗口从发图时刻起算，追问不续期）
    if ctx.get("channel") == "qq":
        last_image = state.get("last_image") or {}
        source = last_image.get("source")
        if source and time.time() - float(last_image.get("ts") or 0) <= IMAGE_FOLLOWUP_WINDOW:
            emit(runtime, "结合上一张图片理解本轮消息…")
            try:
                desc = describe_image_source(source, user_text)
            except Exception as e:
                logger.warning(f"[intake] 图片追问识别失败（{source}）：{e}")
                return {}
            return {"messages": [_append_image_desc(last, [desc])]}
    return {}
