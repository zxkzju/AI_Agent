"""执行节点：按任务清单并行运行子 Agent 并收集结果（子 Agent 内部消息不进入主会话，只回传结果文本与 RAG 命中）"""

import queue
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.runtime import Runtime

from agent.events import brief, emit
from agent.prompts import load_prompt
from agent.state import AgentContext, AgentState
from factory import get_chat_model
from logger_handler import logger
from middleware import monitor_tool
from tools import (
    get_local_city,
    get_weather,
    list_uploaded_files,
    rag_summarize,
    read_uploaded_file,
    replace_in_uploaded_file,
    save_memory,
    web_search,
    write_uploaded_file,
)


def build_worker_agents(store=None, model=None) -> dict:
    """构建各类型子 Agent（compiled create_agent，独立运行、不共享主会话历史）。"""
    model = model or get_chat_model()
    research = create_agent(
        model=model,
        tools=[rag_summarize, web_search, get_local_city, get_weather],
        system_prompt=load_prompt("research_prompt_path"),
        middleware=[monitor_tool],
        context_schema=AgentContext,
    )
    file = create_agent(
        model=model,
        tools=[list_uploaded_files, read_uploaded_file, replace_in_uploaded_file, write_uploaded_file],
        system_prompt=load_prompt("file_prompt_path"),
        middleware=[monitor_tool],
        context_schema=AgentContext,
    )
    memory = create_agent(
        model=model,
        tools=[save_memory],
        system_prompt=load_prompt("memory_prompt_path"),
        middleware=[monitor_tool],
        context_schema=AgentContext,
        store=store,
    )
    code = create_agent(
        model=model,
        tools=[
            rag_summarize,
            web_search,
            list_uploaded_files,
            read_uploaded_file,
            replace_in_uploaded_file,
            write_uploaded_file,
        ],
        system_prompt=load_prompt("code_prompt_path"),
        middleware=[monitor_tool],
        context_schema=AgentContext,
    )
    return {"research": research, "file": file, "memory": memory, "code": code}


def _run_worker(worker, agent_name: str, instruction: str, runtime) -> tuple[str, list[dict]]:
    ctx = runtime.context or {}
    final_text = ""
    tool_names: dict[str, str] = {}
    references: list[dict] = []
    for update in worker.stream(
        {"messages": [HumanMessage(content=instruction)]},
        context=ctx,
        stream_mode="updates",
    ):
        for node_update in update.values():
            if not isinstance(node_update, dict):
                continue
            for m in node_update.get("messages") or []:
                if isinstance(m, AIMessage) and getattr(m, "tool_calls", None):
                    for tc in m.tool_calls:
                        name = tc.get("name", "")
                        tool_names[tc.get("id")] = name
                        args = tc.get("args") or {}
                        args_brief = "，".join(f"{k}={brief(v, 24)}" for k, v in args.items())
                        emit(runtime, f"  [{agent_name}] 调用 {name}" + (f"（{args_brief}）" if args_brief else ""))
                elif isinstance(m, ToolMessage):
                    name = tool_names.get(m.tool_call_id, "")
                    emit(runtime, f"  [{agent_name}] {name} 返回：{brief(m.content, 50)}")
                    artifact = getattr(m, "artifact", None)
                    if name == "rag_summarize" and isinstance(artifact, dict):
                        references.extend(artifact.get("references") or [])
                elif isinstance(m, AIMessage):
                    text = m.content.strip() if isinstance(m.content, str) else ""
                    if text:
                        final_text = text
    return final_text, references


def _task_labels(tasks: list[dict]) -> list[str]:
    # 同一类子 Agent 被派发多个任务时加 #k 区分；每类只有一个时沿用原名
    counts: dict[str, int] = {}
    for t in tasks:
        counts[t.get("agent", "")] = counts.get(t.get("agent", ""), 0) + 1
    seen: dict[str, int] = {}
    labels: list[str] = []
    for t in tasks:
        name = t.get("agent", "")
        if counts[name] > 1:
            seen[name] = seen.get(name, 0) + 1
            labels.append(f"{name}#{seen[name]}")
        else:
            labels.append(name)
    return labels


def make_workers_node(store=None):
    # 按所选模型懒构建并缓存子 Agent（create_agent 只在构建时绑定模型）
    worker_cache: dict[str, dict] = {}

    def _agents_for(model_name: str | None) -> dict:
        model = get_chat_model(model_name)
        key = getattr(model, "model_name", None) or str(model_name or "")
        if key not in worker_cache:
            worker_cache[key] = build_worker_agents(store, model)
        return worker_cache[key]

    def workers_node(state: AgentState, runtime: Runtime[AgentContext]) -> dict:
        ctx = runtime.context or {}
        tasks = state.get("plan") or []
        if not tasks:
            return {"task_results": [], "references": []}
        worker_agents = _agents_for(ctx.get("model"))
        labels = _task_labels(tasks)

        # 子 Agent 在子线程里并行跑：它们产生的事件先入队，统一由节点线程写给 stream_writer，
        # 避免多线程并发调用 stream_writer；每个任务结束时投递 ("done", idx) 哨兵
        events_q: queue.Queue = queue.Queue()
        results: list[dict | None] = [None] * len(tasks)
        refs_per_task: list[list[dict]] = [[] for _ in tasks]

        def run_one(idx: int) -> None:
            task = tasks[idx]
            agent_name = task.get("agent", "")
            instruction = task.get("instruction", "")
            try:
                worker = worker_agents.get(agent_name)
                if worker is None:
                    results[idx] = {
                        "agent": agent_name, "instruction": instruction,
                        "ok": False, "output": "", "error": f"未知任务类型：{agent_name}",
                    }
                    return
                proxy = SimpleNamespace(
                    context=ctx,
                    stream_writer=lambda event: events_q.put(("event", event)),
                )
                try:
                    output, refs = _run_worker(worker, labels[idx], instruction, proxy)
                except Exception as e:
                    logger.error(f"[workers] 任务执行失败（{agent_name}）：{e}")
                    results[idx] = {
                        "agent": agent_name, "instruction": instruction,
                        "ok": False, "output": "", "error": str(e),
                    }
                else:
                    refs_per_task[idx] = refs
                    ok = bool(output)
                    results[idx] = {
                        "agent": agent_name, "instruction": instruction,
                        "ok": ok, "output": output, "error": "" if ok else "子 Agent 未返回内容",
                    }
            finally:
                events_q.put(("done", idx))

        # 所有任务的“开始任务”先按计划顺序发给 UI，再并行启动
        for idx, task in enumerate(tasks):
            emit(runtime, f"开始任务 [{labels[idx]}]：{brief(task.get('instruction', ''))}")

        writer = getattr(runtime, "stream_writer", None)
        with ThreadPoolExecutor(max_workers=len(tasks), thread_name_prefix="worker") as pool:
            futures = [pool.submit(run_one, idx) for idx in range(len(tasks))]
            remaining = len(tasks)
            while remaining:
                kind, payload = events_q.get()
                if kind == "done":
                    remaining -= 1
                    idx = payload
                    r = results[idx] or {}
                    if r.get("ok"):
                        emit(runtime, f"任务 [{labels[idx]}] 完成：{brief(r.get('output'), 50)}")
                    else:
                        emit(runtime, f"任务 [{labels[idx]}] 失败：{brief(r.get('error'), 50)}")
                elif writer is not None:
                    try:
                        writer(payload)
                    except Exception:
                        pass
        for f in futures:
            if f.exception() is not None:
                logger.error(f"[workers] 子任务线程异常：{f.exception()}")

        collected_refs = [ref for refs in refs_per_task for ref in refs]
        references, seen = [], set()
        for ref in collected_refs:
            key = (ref.get("source"), ref.get("snippet"))
            if key not in seen:
                seen.add(key)
                references.append({"source": ref.get("source", "未知"), "snippet": ref.get("snippet", "")})
        return {"task_results": results, "references": references}

    return workers_node
