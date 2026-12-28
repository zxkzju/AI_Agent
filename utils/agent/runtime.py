"""图单例与持久化（Postgres checkpointer + store），首次使用时懒加载"""

import threading

from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.store.postgres import PostgresStore

from agent.graph import build_graph
from db import get_pool

_graph = None
_store = None
_lock = threading.Lock()


def _ensure_initialized() -> None:
    global _graph, _store
    if _graph is not None:
        return
    with _lock:
        if _graph is not None:
            return
        pool = get_pool()
        store = PostgresStore(pool)
        store.setup()
        checkpointer = PostgresSaver(pool)
        checkpointer.setup()
        _store = store
        _graph = build_graph(checkpointer=checkpointer, store=store)


def get_graph():
    _ensure_initialized()
    return _graph


def get_store():
    _ensure_initialized()
    return _store
