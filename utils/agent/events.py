"""向父图 stream_mode="custom" 发送过程事件（仅供 UI 展示，不影响业务）"""


def emit(runtime, label: str) -> None:
    writer = getattr(runtime, "stream_writer", None)
    if writer is None:
        return
    try:
        writer({"type": "step", "label": label})
    except Exception:
        pass


def emit_token(runtime, text: str) -> None:
    writer = getattr(runtime, "stream_writer", None)
    if writer is None:
        return
    try:
        writer({"type": "token", "text": text})
    except Exception:
        pass


def emit_references(runtime, items: list[dict]) -> None:
    writer = getattr(runtime, "stream_writer", None)
    if writer is None:
        return
    try:
        writer({"type": "references", "items": items})
    except Exception:
        pass


def brief(text, limit: int = 60) -> str:
    s = str(text or "").replace("\n", " ").strip()
    return s if len(s) <= limit else s[:limit] + "…"
