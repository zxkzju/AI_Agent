"""规划节点：分析用户问题并派发任务清单"""

from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.runtime import Runtime
from pydantic import BaseModel, Field

from agent.events import brief, emit
from agent.prompts import DEFAULT_SUMMARY, load_prompt
from agent.state import AgentContext, AgentState
from config_handler import agent_conf
from logger_handler import logger
from tools import compressor_llm

MAX_TASKS = int(agent_conf.get("max_tasks", 3))


class PlannedTask(BaseModel):
    agent: Literal["research", "file", "memory", "code"] = Field(description="子 Agent 类型")
    instruction: str = Field(description="自包含的任务指令")


class TaskPlan(BaseModel):
    tasks: list[PlannedTask] = Field(default_factory=list, description="任务清单，闲聊时为空列表")


def _text(msg) -> str:
    return msg.content if isinstance(msg.content, str) else ""


def planner_node(state: AgentState, runtime: Runtime[AgentContext]) -> dict:
    messages = state.get("messages") or []
    is_retry = bool(state.get("retry_feedback"))

    parts = []
    summary = (state.get("summary") or "").strip()
    if summary and summary != DEFAULT_SUMMARY:
        parts.append(f"【前情提要】\n{summary}")
    memory_block = (state.get("memory_block") or "").strip()
    if memory_block:
        parts.append(f"【长期记忆】\n{memory_block}")

    recent = []
    for m in messages[-6:]:
        text = _text(m).strip()
        if text:
            role = "用户" if isinstance(m, HumanMessage) else "助手"
            recent.append(f"{role}: {text}")
    parts.append("【最近对话】\n" + ("\n\n".join(recent) if recent else "（无）"))

    if is_retry:
        parts.append(f"【审核驳回反馈】\n{state['retry_feedback']}")
        results = state.get("task_results") or []
        if results:
            lines = [
                f"- [{r.get('agent')}] {'成功' if r.get('ok') else '失败'}：{r.get('output') or r.get('error')}"
                for r in results
            ]
            parts.append("【上次任务结果】\n" + "\n".join(lines))

    tasks: list[dict] = []
    try:
        system_prompt = load_prompt("planner_prompt_path").replace("{max_tasks}", str(MAX_TASKS))
        decision = compressor_llm.with_structured_output(TaskPlan).invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content="\n\n".join(parts)),
        ])
        tasks = [t.model_dump() for t in decision.tasks][:MAX_TASKS]
    except Exception as e:
        logger.error(f"[planner] 任务规划失败，降级为无任务直接回答：{e}")

    if tasks:
        briefs = "、".join(f"{t['agent']}（{brief(t['instruction'], 30)}）" for t in tasks)
        emit(runtime, f"规划派发 {len(tasks)} 个任务 → {briefs}")
    else:
        emit(runtime, "规划：无需专业任务，直接回答")

    updates: dict = {"plan": tasks, "task_results": [], "references": [], "retry_feedback": ""}
    if not is_retry:
        updates["review_attempts"] = 0
    return updates
