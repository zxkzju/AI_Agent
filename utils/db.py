import os
import threading
from psycopg_pool import ConnectionPool
from psycopg.rows import dict_row

DB_URI = os.getenv("DATABASE_URI", "postgresql://postgres:postgres@localhost:5432/postgres")

_pool: ConnectionPool | None = None
_pool_lock = threading.Lock()


def get_pool() -> ConnectionPool:
    """获取共享连接池（线程安全单例），不依赖 Streamlit。"""
    global _pool
    if _pool is None:
        with _pool_lock:
            if _pool is None:
                _pool = ConnectionPool(
                    # 后台多会话并发生成（checkpointer + store）与页面查询共用该池，容量过小会互相等连接
                    conninfo=DB_URI, min_size=1, max_size=int(os.getenv("DB_POOL_MAX_SIZE", "20")),
                    kwargs={"autocommit": True, "row_factory": dict_row},
                    check=ConnectionPool.check_connection, open=True,
                )
                _pool.check()
    return _pool


# ================= 会话表 Schema =================

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS chat_conversations (
    id SERIAL PRIMARY KEY,
    user_id TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '新对话',
    summary TEXT NOT NULL DEFAULT '无前情提要。',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
)
"""

# 消息正文已由 LangGraph checkpoint 接管，旧版会话表里的 messages 列统一清理
_DROP_LEGACY_COLUMN_SQL = "ALTER TABLE chat_conversations DROP COLUMN IF EXISTS messages"

_CREATE_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_chat_conversations_user
ON chat_conversations (user_id, updated_at DESC)
"""

_schema_ready = False


def ensure_schema() -> None:
    """确保会话表已创建，首次调用后变为 no-op。"""
    global _schema_ready
    if _schema_ready:
        return
    with get_pool().connection() as conn:
        conn.execute(_CREATE_TABLE_SQL)
        conn.execute(_DROP_LEGACY_COLUMN_SQL)
        conn.execute(_CREATE_INDEX_SQL)
    _schema_ready = True
