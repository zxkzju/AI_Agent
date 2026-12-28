"""提示词读取与装配"""

from config_handler import prompts_conf
from path_tool import get_abs_path

DEFAULT_SUMMARY = "无前情提要。"


def load_prompt(path_key: str) -> str:
    with open(get_abs_path(prompts_conf[path_key]), "r", encoding="utf-8") as f:
        return f.read().strip()


def build_writer_prompt(channel: str, memory_block: str = "", summary: str = "") -> str:
    """writer 节点的系统提示词：通用回答要求 + 渠道人设 + 长期记忆 + 前情提要。"""
    parts = [load_prompt("writer_prompt_path")]
    if channel == "qq":
        parts.append(load_prompt("qq_persona_path"))

    memory_block = (memory_block or "").strip()
    if memory_block:
        parts.append(f"【用户长期记忆（系统自动提供，无需调用工具查询）】\n{memory_block}")

    summary = (summary or "").strip()
    if summary and summary != DEFAULT_SUMMARY:
        parts.append(f"【前情提要（必读）】\n{summary}\n请结合此背景回答用户的最新问题。")

    return "\n\n".join(parts)
