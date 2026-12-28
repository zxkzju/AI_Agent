#后台生成管理：生成放到后台线程跑，页面只读快照渲染；同时探测哪些会话还没等到回复
import threading
import time

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from agent import get_graph
from conversation_store import active_title, touch_conversation
from db import get_pool
from logger_handler import logger


class Run:
    """一次后台生成任务。跨脚本重跑存活，页面只通过 snapshot() 读取。"""

    def __init__(self, thread_id: str, user_id: str, resume: bool, pending_msg_id: str | None = None):
        self.thread_id = thread_id
        self.user_id = user_id
        self.resume = resume
        self.pending_msg_id = pending_msg_id
        self.status = "running"  # running | done | error
        self.steps: list[str] = []
        self.answer_text = ""
        self.references: list = []
        self.error: str | None = None
        self.version = 0  # 每次状态变化 +1，供页面轮询判断是否需要重绘
        self.cancel_requested = False
        self.started_at = time.time()
        self.finished_at: float | None = None
        self.lock = threading.Lock()

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "thread_id": self.thread_id,
                "status": self.status,
                "resume": self.resume,
                "steps": list(self.steps),
                "answer_text": self.answer_text,
                "references": list(self.references),
                "error": self.error,
                "version": self.version,
            }

    def set_final(self, status: str, error: str | None = None) -> None:
        # 终态与 version 一起在锁内公开，页面不会读到半成品状态
        with self.lock:
            if error is not None:
                self.error = error
            self.status = status
            self.version += 1


class RunManager:
    def __init__(self):
        self._lock = threading.Lock()
        self._runs: dict[str, Run] = {}
        self._failed: dict[str, str] = {}  # thread_id -> 续跑失败时对应的待回复消息 id

    # ---------- 页面侧接口 ----------
    def start_new(self, thread_id: str, input_state: dict, config: dict, context: dict, user_id: str) -> Run | None:
        """新消息触发的生成；同一会话已有任务在跑时返回 None。"""
        with self._lock:
            cur = self._runs.get(thread_id)
            if cur is not None and cur.status == "running":
                return None
            run = Run(thread_id, user_id, resume=False)
            self._runs[thread_id] = run
            self._failed.pop(thread_id, None)
        threading.Thread(
            target=self._worker_new, args=(run, input_state, config, context),
            daemon=True, name=f"run-{thread_id}",
        ).start()
        return run

    def start_resume(self, thread_id: str, config: dict, context: dict, user_id: str, pending_msg_id: str | None) -> Run | None:
        """给没等到回复的会话在后台补完这一轮；已在跑/已失败过（同一条消息）则跳过。"""
        with self._lock:
            cur = self._runs.get(thread_id)
            if cur is not None and cur.status == "running":
                return None
            if pending_msg_id and self._failed.get(thread_id) == pending_msg_id:
                return None
            run = Run(thread_id, user_id, resume=True, pending_msg_id=pending_msg_id)
            self._runs[thread_id] = run
        threading.Thread(
            target=self._worker_resume, args=(run, config, context),
            daemon=True, name=f"resume-{thread_id}",
        ).start()
        return run

    def get(self, thread_id: str) -> Run | None:
        with self._lock:
            return self._runs.get(thread_id)

    def is_running(self, thread_id: str) -> bool:
        run = self.get(thread_id)
        return run is not None and run.status == "running"

    def is_failed(self, thread_id: str, msg_id: str | None) -> bool:
        with self._lock:
            failed = self._failed.get(thread_id)
            if msg_id is None:
                return failed is not None and failed == msg_id
            return failed == msg_id

    def discard(self, thread_id: str) -> None:
        """页面消费完完成/失败的结果后丢弃，避免长期占内存。"""
        with self._lock:
            run = self._runs.get(thread_id)
            if run is not None and run.status != "running":
                self._runs.pop(thread_id, None)

    def cancel(self, thread_id: str) -> None:
        run = self.get(thread_id)
        if run is not None:
            run.cancel_requested = True

    def signature(self) -> tuple:
        with self._lock:
            return tuple(sorted((tid, r.status, r.version) for tid, r in self._runs.items()))

    # ---------- 后台线程 ----------
    @staticmethod
    def _consume(run: Run, graph, input_state, config: dict, context: dict) -> None:
        if run.cancel_requested:
            return
        gen = graph.stream(input_state, config, context=context, stream_mode="custom")
        try:
            for event in gen:
                if run.cancel_requested:
                    break
                if not isinstance(event, dict):
                    continue
                etype = event.get("type")
                with run.lock:
                    if etype == "step":
                        label = event.get("label")
                        if label:
                            run.steps.append(label)
                    elif etype == "references":
                        run.references = event.get("items") or []
                    elif etype == "token":
                        run.answer_text += event.get("text", "")
                    run.version += 1
        finally:
            gen.close()

    def _worker_new(self, run: Run, input_state: dict, config: dict, context: dict) -> None:
        graph = get_graph()
        try:
            self._consume(run, graph, input_state, config, context)
        except Exception as e:
            run.finished_at = time.time()
            if run.cancel_requested:
                run.set_final("done")
                return
            logger.error(f"[run_manager] 生成回复失败（{run.thread_id}）：{e}")
            # 撤回本轮悬空的用户消息，避免下一轮出现连续两条用户消息
            try:
                cur = list((graph.get_state(config).values or {}).get("messages") or [])
                if cur and isinstance(cur[-1], HumanMessage) and getattr(cur[-1], "id", None):
                    graph.update_state(config, {"messages": [RemoveMessage(id=cur[-1].id)]})
            except Exception as rollback_err:
                logger.warning(f"[run_manager] 回滚失败的用户消息出错：{rollback_err}")
            self._finish(run, graph, config, "error", str(e))
        else:
            self._finish(run, graph, config, "done")

    def _worker_resume(self, run: Run, config: dict, context: dict) -> None:
        graph = get_graph()
        try:
            # 先不带输入续跑：从被中断的 checkpoint 断点继续（已完成的步骤不重跑）
            self._consume(run, graph, None, config, context)
            cur = list((graph.get_state(config).values or {}).get("messages") or [])
            if not run.cancel_requested and cur and isinstance(cur[-1], HumanMessage):
                # 没有可续跑的断点：把这条用户消息原样重放（同 id 不会重复进历史）
                pending = cur[-1]
                replay = HumanMessage(
                    content=pending.content,
                    id=getattr(pending, "id", None),
                    additional_kwargs=dict(pending.additional_kwargs or {}),
                )
                self._consume(run, graph, {"messages": [replay]}, config, context)
            cur = list((graph.get_state(config).values or {}).get("messages") or [])
            if not run.cancel_requested and not (cur and isinstance(cur[-1], AIMessage)):
                raise RuntimeError("未生成有效回复")
        except Exception as e:
            if run.cancel_requested:
                run.finished_at = time.time()
                run.set_final("done")
                return
            logger.error(f"[run_manager] 续跑未完成的回复失败（{run.thread_id}）：{e}")
            error = str(e)
            if run.pending_msg_id:
                with self._lock:
                    self._failed[run.thread_id] = run.pending_msg_id
            self._finish(run, graph, config, "error", error)
        else:
            self._finish(run, graph, config, "done")

    def _finish(self, run: Run, graph, config: dict, status: str, error: str | None = None) -> None:
        run.finished_at = time.time()
        if status == "done" and not run.cancel_requested and run.thread_id.startswith("web:"):
            # 成功后更新会话活跃时间/标题（会话列表按 updated_at 排序），须在公开终态前完成
            try:
                conv_id = int(run.thread_id.split(":", 1)[1])
                messages = list((graph.get_state(config).values or {}).get("messages") or [])
                touch_conversation(conv_id, run.user_id, new_title=active_title(messages))
            except Exception as e:
                logger.warning(f"[run_manager] 更新会话时间/标题失败（{run.thread_id}）：{e}")
        run.set_final(status, error)


# ---------- 未回复会话探测 ----------
_serde = JsonPlusSerializer()
_pending_cache: dict[tuple[str, str], tuple[bool, str | None]] = {}
_pending_cache_lock = threading.Lock()


def pending_map(thread_ids: list[str]) -> dict[str, str | None]:
    """{thread_id: 末尾未回复用户消息 id}：主图最新 checkpoint 的最后一条是用户消息即视为未回复。
    解码结果按 (thread_id, messages 版本) 缓存，状态没变化时几乎零开销。"""
    if not thread_ids:
        return {}
    with get_pool().connection() as conn:
        rows = conn.execute(
            "SELECT l.thread_id, l.ver, b.type, b.blob FROM ("
            "  SELECT DISTINCT ON (thread_id) thread_id, "
            "  checkpoint->'channel_versions'->>'messages' AS ver "
            "  FROM checkpoints WHERE thread_id = ANY(%s) AND checkpoint_ns = '' "
            "  ORDER BY thread_id, checkpoint_id DESC"
            ") l JOIN checkpoint_blobs b ON b.thread_id = l.thread_id "
            "AND b.checkpoint_ns = '' AND b.channel = 'messages' AND b.version = l.ver",
            (list(thread_ids),),
        ).fetchall()
    pending: dict[str, str | None] = {}
    for row in rows:
        key = (row["thread_id"], row["ver"])
        cached = _pending_cache.get(key)
        if cached is None:
            try:
                messages = _serde.loads_typed((row["type"], row["blob"]))
                if isinstance(messages, list) and messages and isinstance(messages[-1], HumanMessage):
                    cached = (True, getattr(messages[-1], "id", None))
                else:
                    cached = (False, None)
            except Exception as e:
                logger.warning(f"[run_manager] 解析会话消息状态失败（{row['thread_id']}）：{e}")
                cached = (False, None)
            with _pending_cache_lock:
                if len(_pending_cache) > 2000:
                    _pending_cache.clear()
                _pending_cache[key] = cached
        if cached[0]:
            pending[row["thread_id"]] = cached[1]
    return pending


# 进程内全局单例（Streamlit 脚本每次重跑都复用同一个实例，后台线程不受重跑影响）
runs = RunManager()
