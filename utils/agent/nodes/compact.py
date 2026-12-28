"""会话压缩：消息数超阈值时把最老的消息并入前情提要，并用 RemoveMessage 裁掉"""

from langchain_core.messages import RemoveMessage
from langgraph.runtime import Runtime

from agent.events import emit
from agent.prompts import DEFAULT_SUMMARY
from agent.state import AgentContext, AgentState
from config_handler import agent_conf
from logger_handler import logger
from memory_utils import summarize_history

MAX_MESSAGES = agent_conf.get("compact_max_messages", 10)
KEEP_TAIL = agent_conf.get("compact_keep_tail", 4)
SUMMARY_FAILED = "前情摘要生成失败，请重试。"
ROLE_MAP = {"human": "user", "ai": "assistant"}


def should_compact(state: AgentState) -> str:
    return "compact" if len(state.get("messages") or []) > MAX_MESSAGES else "end"


def _message_text(msg) -> str:
    content = getattr(msg, "content", "")
    return content if isinstance(content, str) else ""


def compact_node(state: AgentState, runtime: Runtime[AgentContext]) -> dict:
    messages = state.get("messages") or []
    if len(messages) <= MAX_MESSAGES:
        return {}

    # 保留最近至少 KEEP_TAIL 条，切点回退到干净的轮次边界（Human 消息）
    cut = min(max(len(messages) - KEEP_TAIL, 1), len(messages) - 1)
    while cut > 1 and messages[cut].type != "human":
        cut -= 1

    old_messages = messages[:cut]
    old_text = "\n".join(
        f"{ROLE_MAP.get(m.type, m.type)}: {_message_text(m)}" for m in old_messages
    )
    prev_summary = state.get("summary") or "无前情提要。"
    combined_text = f"之前的摘要：{prev_summary}\n\n最近对话：\n{old_text}"

    new_summary = (summarize_history(combined_text) or "").strip()
    if not new_summary or new_summary in (SUMMARY_FAILED, DEFAULT_SUMMARY):
        logger.error("[compact] 摘要生成失败，本轮跳过压缩")
        emit(runtime, "压缩前情提要失败，本轮跳过")
        return {}

    removals = [RemoveMessage(id=m.id) for m in old_messages if getattr(m, "id", None)]
    logger.info(f"[compact] 压缩 {len(removals)} 条消息，保留最近 {len(messages) - cut} 条")
    emit(runtime, f"压缩前情提要：并入 {len(removals)} 条旧消息，保留最近 {len(messages) - cut} 条")
    return {"messages": removals, "summary": new_summary}
