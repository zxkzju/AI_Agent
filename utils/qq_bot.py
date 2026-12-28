import asyncio
import logging
import os
import re
from logging.handlers import TimedRotatingFileHandler

# QQ 机器人进程的日志统一写到 logs/qq/，必须在导入 logger_handler 之前设置
os.environ["AGENT_LOG_SUBDIR"] = "qq"

import botpy
from botpy.message import C2CMessage, GroupMessage
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage

from agent import get_graph
from logger_handler import LOG_DIR, logger

# ================= 配置 =================
APP_ID = "1906521915"
APP_SECRET = os.getenv("APP_SECRET")

# ================= 群全量消息（不@也能聊） =================
# 前置条件：手机QQ群设置里把「机器人可获取的群聊消息范围」设为「获取群内全部消息」
# 全量模式下群里每条消息都会推给机器人，满足任一条件才回复，避免刷屏：
#   1) 消息 @ 了机器人
#   2) 消息内容包含触发词 TRIGGER_KEYWORDS
#   3) 消息带图片（手机QQ图片和文字不能一起发，所以纯图也算找它）
#   4) 群 openid 在 ALL_REPLY_GROUPS 里（该群每条消息都回复，慎用）
TRIGGER_KEYWORDS = ["林克"]
ALL_REPLY_GROUPS = set()  # 群 openid 可从不@说话时的控制台日志里复制

_SEEN_MSG_IDS = {}


def _is_duplicate(msg_id) -> bool:
    if not msg_id:
        return False
    if msg_id in _SEEN_MSG_IDS:
        return True
    _SEEN_MSG_IDS[msg_id] = True
    if len(_SEEN_MSG_IDS) > 500:
        _SEEN_MSG_IDS.pop(next(iter(_SEEN_MSG_IDS)))
    return False


def _is_at_me(message) -> bool:
    return any(m.get("is_you") for m in (message.raw.get("mentions") or []))


def _has_image(message) -> bool:
    for att in (getattr(message, "attachments", None) or []):
        ctype = str(getattr(att, "content_type", "") or "")
        if ctype and not ctype.startswith("image"):
            continue
        if getattr(att, "url", None) and str(att.url).startswith("http"):
            return True
    return False


def _strip_mentions(content: str | None) -> str:
    return re.sub(r"<@[^>]*>", "", content or "").strip()


def init_agent():
    get_graph()
    print("✅ Agent 初始化完成，等待 QQ 消息...")


def _extract_reply(state) -> str:
    # 最终回答由 writer 节点产出，取本轮（最后一条用户消息之后）最后一条不含工具调用的 AI 消息
    for m in reversed(state.get("messages") or []):
        if isinstance(m, HumanMessage):
            break
        if isinstance(m, AIMessage) and not getattr(m, "tool_calls", None):
            content = m.content if isinstance(m.content, str) else ""
            if content.strip():
                return content.strip()
    return ""


def _cleanup_failed_turn(config: dict) -> None:
    # 生成失败时撤回本轮悬空的用户消息，避免下一轮出现连续两条用户消息
    try:
        graph = get_graph()
        messages = list((graph.get_state(config).values or {}).get("messages") or [])
        if messages and isinstance(messages[-1], HumanMessage) and getattr(messages[-1], "id", None):
            graph.update_state(config, {"messages": [RemoveMessage(id=messages[-1].id)]})
    except Exception as e:
        logger.warning(f"[qq_bot] 回滚失败的用户消息出错：{e}")


def _run_graph_sync(user_query: str, image_url: str | None, user_id: str) -> str:
    # 图片理解（本轮图片 / 300s 内图片追问）交给图里的 intake 节点处理
    text = (user_query or "").strip()
    content = text or ("请查看我发送的图片" if image_url else "")
    input_state: dict = {
        "messages": [HumanMessage(content=content, additional_kwargs={"display": text})]
    }
    if image_url:
        input_state["pending_images"] = [image_url]

    config = {"configurable": {"thread_id": f"qq:{user_id}"}}
    context = {"user_id": user_id, "channel": "qq"}
    try:
        state = get_graph().invoke(input_state, config, context=context)
    except Exception as e:
        logger.error(f"[qq_bot] 生成回复失败（{user_id}）：{e}")
        _cleanup_failed_turn(config)
        return "哎呀，我刚刚系统出bug了！"
    return _extract_reply(state) or "我脑子卡壳了。"


def get_image_url(message) -> str:
    """【修复2】提取图片 URL，无视 content_type 限制"""
    if hasattr(message, "attachments") and message.attachments:
        for att in message.attachments:
            # 只要能拿到 url 并且里面有 http，就认定是附件
            if hasattr(att, "url") and att.url and str(att.url).startswith("http"):
                return att.url
    return None

class MyQQBot(botpy.Client):
    async def on_ready(self):
        print(f"✅ 机器人「{self.robot.name}」已上线！")

    async def _reply_group(self, message: GroupMessage, tag: str, user_query: str):
        user_id = message.author.member_openid
        group_id = message.group_openid
        image_url = get_image_url(message)

        if not user_query and not image_url:
            return

        print(f"📩 {tag} [{user_id}] 群[{group_id}]: 文字='{user_query}', 图片={'有' if image_url else '无'}")
        reply_text = await asyncio.to_thread(_run_graph_sync, user_query, image_url, user_id)
        await message.reply(content=reply_text)

    async def on_group_at_message_create(self, message: GroupMessage):
        if _is_duplicate(message.id):
            return
        await self._reply_group(message, "群聊@", _strip_mentions(message.content))

    async def on_group_message_create(self, message: GroupMessage):
        # 群消息全量模式：群里每条消息都会推送，需在群里开启「获取群内全部消息」
        if _is_duplicate(message.id) or getattr(message.author, "bot", False):
            return
        user_query = _strip_mentions(message.content)
        if not user_query and not get_image_url(message):
            return
        hit = (
            _is_at_me(message)
            or _has_image(message)
            or message.group_openid in ALL_REPLY_GROUPS
            or any(k in user_query for k in TRIGGER_KEYWORDS)
        )
        if not hit:
            return
        await self._reply_group(message, "群全量", user_query)

    async def on_c2c_message_create(self, message: C2CMessage):
        if _is_duplicate(message.id):
            return
        user_query = message.content.strip()
        user_id = message.author.user_openid
        msg_id = message.id
        image_url = get_image_url(message)

        if not user_query and not image_url:
            return

        print(f"📩 私聊 [{user_id}]: 文字='{user_query}', 图片={'有' if image_url else '无'}")

        # 发送原生“输入中”状态
        try:
            await message._api.post_c2c_message(
                openid=user_id, msg_type=6, msg_id=msg_id, msg_seq=1,
                input_notify={"input_type": 1, "input_second": 60}
            )
        except Exception:
            pass

        reply_text = await asyncio.to_thread(_run_graph_sync, user_query, image_url, user_id)

        # 发送正式回复
        await message._api.post_c2c_message(
            openid=user_id, msg_type=0, msg_id=msg_id, msg_seq=2, content=reply_text
        )

def _bot_log_handler() -> dict:
    # botpy 自身的日志也放到 logs/qq/（按天滚动保留 7 份），不再落在当前工作目录
    return {
        "handler": TimedRotatingFileHandler,
        "format": "%(asctime)s\t[%(levelname)s]\t(%(filename)s:%(lineno)s)%(funcName)s\t%(message)s",
        "level": logging.DEBUG,
        "when": "D",
        "backupCount": 7,
        "encoding": "utf-8",
        "filename": os.path.join(LOG_DIR, "botpy.log"),
    }


if __name__ == "__main__":
    init_agent()
    intents = botpy.Intents(public_messages=True)
    client = MyQQBot(intents=intents, ext_handlers=[_bot_log_handler()])
    client.run(appid=APP_ID, secret=APP_SECRET)
