"""图状态与运行时上下文定义"""

from typing import Literal, NotRequired, TypedDict

from langchain.agents import AgentState as BaseAgentState


class AgentState(BaseAgentState):
    """checkpoint 持久化的图状态（在 AgentState.messages 基础上扩展）"""

    summary: NotRequired[str]
    memory_block: NotRequired[str]
    pending_images: NotRequired[list[str]]
    last_image: NotRequired[dict]  # {"source": str, "ts": float}

    # 多 Agent 协作
    plan: NotRequired[list[dict]]          # planner 派发的任务清单 [{"agent", "instruction"}]
    task_results: NotRequired[list[dict]]  # workers 执行结果 [{"agent", "instruction", "ok", "output", "error"}]
    references: NotRequired[list[dict]]    # 本轮 RAG 命中的参考资料 [{"source", "snippet"}]
    review_attempts: NotRequired[int]      # 本轮已被审核驳回的次数
    review_passed: NotRequired[bool]
    retry_feedback: NotRequired[str]


class AgentContext(TypedDict):
    """单次运行注入的上下文（不持久化）"""

    user_id: str
    channel: Literal["web", "qq"]
    model: NotRequired[str]  # 本轮使用的聊天模型名，缺省用配置默认模型
