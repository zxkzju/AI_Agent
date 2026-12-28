"""总结回答节点：结合任务结果、前情提要与长期记忆，生成给用户的最终回复（唯一面向用户的环节）"""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.runtime import Runtime

from agent.events import emit, emit_references, emit_token
from agent.prompts import build_writer_prompt
from agent.state import AgentContext, AgentState
from factory import get_chat_model


def writer_node(state: AgentState, runtime: Runtime[AgentContext]) -> dict:
    ctx = runtime.context or {}
    channel = ctx.get("channel", "web")
    messages = list(state.get("messages") or [])
    tasks = state.get("plan") or []
    results = state.get("task_results") or []
    references = state.get("references") or []

    system_text = build_writer_prompt(
        channel,
        memory_block=state.get("memory_block") or "",
        summary=state.get("summary") or "",
    )

    llm_messages = [SystemMessage(content=system_text), *messages]
    if tasks:
        lines = [
            f"- [{r.get('agent')}] {'成功' if r.get('ok') else '失败'}：{r.get('output') or r.get('error')}"
            for r in results
        ]
        llm_messages.append(HumanMessage(
            content=(
                "【任务执行结果（内部资料，不要向用户提及任务或流程）】\n"
                + "\n".join(lines)
                + "\n\n请基于以上结果回答我最新发送的问题。"
            )
        ))
        emit(runtime, f"生成最终回答（依据 {len(results)} 个任务结果）")
    else:
        emit(runtime, "生成最终回答")

    if references:
        emit_references(runtime, references)

    # 逐 token 流式生成：token 经 custom 事件发给 UI，同时拼出完整回答存回状态
    model = get_chat_model(ctx.get("model"))
    answer = ""
    for chunk in model.stream(llm_messages):
        text = chunk.content if isinstance(chunk.content, str) else ""
        if text:
            answer += text
            emit_token(runtime, text)
    extra = {"references": references} if references else {}
    return {"messages": [AIMessage(content=answer, additional_kwargs=extra)]}
