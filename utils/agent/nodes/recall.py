"""长期记忆自动召回：把 Store 里该用户的记忆注入 memory_block"""

from langgraph.runtime import Runtime

from agent.events import emit
from agent.state import AgentContext, AgentState
from config_handler import agent_conf
from logger_handler import logger

MEMORY_FETCH_LIMIT = int(agent_conf.get("memory_fetch_limit", 50))


def recall_node(state: AgentState, runtime: Runtime[AgentContext]) -> dict:
    store = runtime.store
    if store is None:
        return {"memory_block": ""}

    ctx = runtime.context or {}
    user_id = ctx.get("user_id", "default_user")
    try:
        items = store.search((user_id, "memories"), limit=MEMORY_FETCH_LIMIT)
    except Exception as e:
        logger.error(f"[recall] 查询长期记忆失败：{e}")
        return {"memory_block": ""}

    if not items:
        emit(runtime, "召回长期记忆：无")
        return {"memory_block": ""}
    emit(runtime, f"召回长期记忆 {len(items)} 条")
    items = sorted(items, key=lambda it: it.updated_at)
    lines = [f"- {item.value.get('content', '')}" for item in items]
    return {"memory_block": "\n".join(lines)}
