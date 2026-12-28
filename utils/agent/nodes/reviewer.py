"""审核节点：审查任务结果是否足以回答问题，不通过则给出重派指示"""

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.runtime import Runtime
from pydantic import BaseModel, Field

from agent.events import brief, emit
from agent.prompts import load_prompt
from agent.state import AgentContext, AgentState
from config_handler import agent_conf
from logger_handler import logger
from tools import compressor_llm

MAX_RETRIES = int(agent_conf.get("review_max_retries", 1))


class ReviewDecision(BaseModel):
    passed: bool = Field(description="任务结果是否足以回答问题")
    retry_instructions: str = Field(default="", description="不通过时给规划器的重派指示")


def _text(msg) -> str:
    return msg.content if isinstance(msg.content, str) else ""


def reviewer_node(state: AgentState, runtime: Runtime[AgentContext]) -> dict:
    tasks = state.get("plan") or []
    results = state.get("task_results") or []
    attempts = int(state.get("review_attempts") or 0)

    if not tasks:
        emit(runtime, "审核：无需任务，直接放行")
        return {"review_passed": True, "retry_feedback": ""}

    messages = state.get("messages") or []
    last_human = next((m for m in reversed(messages) if isinstance(m, HumanMessage)), None)
    question = _text(last_human).strip() if last_human else ""

    plan_desc = "\n".join(f"- [{t.get('agent')}] {t.get('instruction')}" for t in tasks)
    result_desc = "\n".join(
        f"- [{r.get('agent')}] {'成功' if r.get('ok') else '失败'}：{r.get('output') or r.get('error')}"
        for r in results
    )
    content = (
        f"【用户最新问题】\n{question}\n\n"
        f"【任务清单】\n{plan_desc}\n\n"
        f"【任务执行结果】\n{result_desc}\n\n"
        f"【已重试次数】{attempts}/{MAX_RETRIES}"
    )

    try:
        decision = compressor_llm.with_structured_output(ReviewDecision).invoke([
            SystemMessage(content=load_prompt("review_prompt_path")),
            HumanMessage(content=content),
        ])
        passed = bool(decision.passed)
        retry_instructions = (decision.retry_instructions or "").strip()
    except Exception as e:
        logger.error(f"[reviewer] 审核模型调用失败，默认通过：{e}")
        emit(runtime, "审核模型调用失败，直接放行")
        return {"review_passed": True, "retry_feedback": ""}

    if passed:
        emit(runtime, "审核通过")
        return {"review_passed": True, "retry_feedback": ""}

    if attempts >= MAX_RETRIES:
        emit(runtime, "审核未通过，但重试次数已用尽，直接回答")
        return {"review_passed": True, "retry_feedback": ""}

    feedback = retry_instructions or "任务结果不足，请调整方式重新规划"
    emit(runtime, f"审核未通过，重新派发：{brief(feedback, 40)}")
    return {"review_passed": False, "review_attempts": attempts + 1, "retry_feedback": feedback}


def route_after_review(state: AgentState) -> str:
    return "writer" if state.get("review_passed", True) else "planner"
