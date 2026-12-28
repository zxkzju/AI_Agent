#会话存储：把每个用户的会话元数据持久化到 Postgres（消息正文由 LangGraph checkpoint 保存）
from langchain_core.messages import HumanMessage
from db import get_pool, ensure_schema

DEFAULT_TITLE = "新对话"
IMAGE_PLACEHOLDER = "（发送了图片）"
ATTACH_PLACEHOLDER = "（发送了附件）"


def active_title(messages)->str|None:
    """会话标题：取第一条用户原始文字（display），避免把图片描述/文件预览截进标题；纯附件占位文案不作标题。"""
    for m in messages or []:
        if isinstance(m,HumanMessage):
            extra=m.additional_kwargs or {}
            text=(extra.get("display") or (m.content if isinstance(m.content,str) else "")).strip()
            if text and text not in (IMAGE_PLACEHOLDER,ATTACH_PLACEHOLDER):
                return text[:20]+("…" if len(text)>20 else "")
    return None


def create_conversation(user_id:str)->dict:
    ensure_schema()
    with get_pool().connection() as conn:
        row=conn.execute(
            "INSERT INTO chat_conversations (user_id) VALUES (%s) "
            "RETURNING id, title, summary",
            (user_id,),
        ).fetchone()
    return row


def list_conversations(user_id:str,limit:int=50)->list[dict]:
    ensure_schema()
    with get_pool().connection() as conn:
        return conn.execute(
            "SELECT id, title, updated_at FROM chat_conversations "
            "WHERE user_id = %s ORDER BY updated_at DESC LIMIT %s",
            (user_id,limit),
        ).fetchall()


def get_conversation(conversation_id:int,user_id:str)->dict|None:
    ensure_schema()
    with get_pool().connection() as conn:
        return conn.execute(
            "SELECT id, title, summary FROM chat_conversations "
            "WHERE id = %s AND user_id = %s",
            (conversation_id,user_id),
        ).fetchone()


def delete_conversation(conversation_id:int,user_id:str)->int:
    ensure_schema()
    with get_pool().connection() as conn:
        cur=conn.execute(
            "DELETE FROM chat_conversations WHERE id = %s AND user_id = %s",
            (conversation_id,user_id),
        )
        return cur.rowcount


def touch_conversation(conversation_id:int,user_id:str,new_title:str|None=None)->None:
    """只更新活跃时间与（仍是默认标题时的）标题；消息由 LangGraph checkpoint 保存。"""
    ensure_schema()
    with get_pool().connection() as conn:
        conn.execute(
            "UPDATE chat_conversations SET updated_at = now(), "
            "title = CASE WHEN title = %s AND %s::text IS NOT NULL THEN %s ELSE title END "
            "WHERE id = %s AND user_id = %s",
            (DEFAULT_TITLE,new_title,new_title,conversation_id,user_id),
        )
