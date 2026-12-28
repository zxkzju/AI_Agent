from tools import compressor_llm
from langchain_core.messages import SystemMessage
from logger_handler import logger

def summarize_history(history_text: str) -> str:
    """调用大模型对历史对话进行摘要压缩，结果自动去除空白字符并容错返回默认值。"""
    prompt = (
        "你是一个无情的记忆压缩器。请阅读以下用户与AI的历史对话，"
        "提取出关于用户的关键信息（姓名、偏好、正在讨论的核心话题等），"
        "压缩成一段不超过150字的“前情提要”。不要输出废话，直接输出提要内容。"
        f"历史对话：{history_text}"
    )
    try:
        response = compressor_llm.invoke([SystemMessage(content=prompt)])
        content = getattr(response, "content", None) or ""
        return str(content).strip() or "无前情提要。"
    except Exception as e:
        logger.error(f"摘要压缩失败: {e}")
        return "前情摘要生成失败，请重试。"
