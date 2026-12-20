#会话存储：把每个用户的聊天记录按会话持久化到 Postgres
from psycopg.types.json import Jsonb
from db import get_pool, ensure_schema

DEFAULT_TITLE = "新对话"
DEFAULT_SUMMARY = "无前情提要。"


def create_conversation(user_id:str,greeting:str)->dict:
    ensure_schema()
    messages=[{"role":"assistant","content":greeting}]
    with get_pool().connection() as conn:
        row=conn.execute(
            "INSERT INTO chat_conversations (user_id, messages) VALUES (%s, %s) "
            "RETURNING id, title, summary, messages",
            (user_id,Jsonb(messages)),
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
            "SELECT id, title, summary, messages FROM chat_conversations "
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


def update_conversation(conversation_id:int,user_id:str,messages:list,summary:str,new_title:str|None=None)->None:
    ensure_schema()
    with get_pool().connection() as conn:
        conn.execute(
            "UPDATE chat_conversations SET messages = %s, summary = %s, updated_at = now(), "
            "title = CASE WHEN title = %s AND %s::text IS NOT NULL THEN %s ELSE title END "
            "WHERE id = %s AND user_id = %s",
            (Jsonb(messages),summary,DEFAULT_TITLE,new_title,new_title,conversation_id,user_id),
        )
