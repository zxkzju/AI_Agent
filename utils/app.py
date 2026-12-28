import streamlit as st
import hashlib
import os
import time
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage
from agent import get_graph
from agent.prompts import DEFAULT_SUMMARY
from factory import get_chat_model_options
from logger_handler import logger
from rag_service import get_rag_service
from file_handler import (
    save_uploaded_file,
    list_user_uploaded_files,
    resolve_user_file,
    delete_user_uploaded_file,
    save_user_image,
    resolve_user_image,
    extract_text_from_bytes,
)
from user_store import register_user, verify_user
import conversation_store

CHAT_FILE_PREVIEW_CHARS = 8000
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")
CHAT_FILE_TYPES = ["png", "jpg", "jpeg", "webp", "pdf", "doc", "docx", "txt", "md"]
IMAGE_PLACEHOLDER = "（发送了图片）"
ATTACH_PLACEHOLDER = "（发送了附件）"

# 初始化 RAG 服务（全局单例，与工具共用同一个实例）
rag_service = get_rag_service()

def _reset_kb_uploader():
    # 删除知识库文件后清掉上传标记并重建上传控件，否则同一文件再次上传会被去重标记跳过
    st.session_state.pop("last_uploaded", None)
    st.session_state["kb_uploader_reset"] = st.session_state.get("kb_uploader_reset", 0) + 1

def delete_kb_source(source: str):
    rag_service.delete_user_source(st.session_state["user_id"], source)
    _reset_kb_uploader()

def clear_kb():
    rag_service.clear_user_documents(st.session_state["user_id"])
    st.session_state["confirm_clear_kb"] = False
    _reset_kb_uploader()

def delete_work_file(filename: str):
    delete_user_uploaded_file(st.session_state["user_id"], filename)
    st.session_state.pop("last_work_upload", None)
    st.session_state["work_uploader_reset"] = st.session_state.get("work_uploader_reset", 0) + 1

st.title("智能回复系统")
st.divider()

# --- 1. 登录/注册逻辑 ---
if "user_id" not in st.session_state:
    st.session_state["user_id"] = None
if "messages" not in st.session_state:
    st.session_state["messages"] = []

# --- LangGraph 会话读写辅助 ---
def _thread_config(conversation_id: int | None = None) -> dict:
    cid = conversation_id if conversation_id is not None else st.session_state["conversation_id"]
    return {"configurable": {"thread_id": f"web:{cid}"}}

def _agent_context() -> dict:
    return {
        "user_id": st.session_state["user_id"],
        "channel": "web",
        "model": st.session_state.get("chat_model_name"),
    }

def _load_conversation(conv: dict):
    st.session_state["conversation_id"] = conv["id"]
    values = get_graph().get_state(_thread_config(conv["id"])).values or {}
    st.session_state["messages"] = list(values.get("messages") or [])

def _start_new_conversation(greeting: str):
    user = st.session_state["user_id"]
    conv = conversation_store.create_conversation(user)
    get_graph().update_state(
        _thread_config(conv["id"]),
        {"messages": [AIMessage(content=greeting)], "summary": DEFAULT_SUMMARY},
    )
    _load_conversation(conv)

def _ensure_active_conversation(greeting: str | None = None):
    # 没有激活会话时恢复最近一次会话，没有历史则新建（兼容热重载后 session 丢失的情况）
    if st.session_state.get("conversation_id") is not None:
        return
    user = st.session_state["user_id"]
    convs = conversation_store.list_conversations(user)
    if convs:
        _load_conversation(conversation_store.get_conversation(convs[0]["id"], user))
    else:
        _start_new_conversation(greeting or f"你好 {user}！有什么能帮助你的？")

def enter_chat(user_name: str, greeting: str):
    st.session_state["user_id"] = user_name
    st.session_state["conversation_id"] = None
    _ensure_active_conversation(greeting)
    st.rerun() # 刷新页面进入聊天

def new_conversation():
    user = st.session_state["user_id"]
    _start_new_conversation(f"你好 {user}！有什么能帮助你的？")

def switch_conversation(conversation_id: int):
    conv = conversation_store.get_conversation(conversation_id, st.session_state["user_id"])
    if conv:
        _load_conversation(conv)

def delete_chat(conversation_id: int):
    conversation_store.delete_conversation(conversation_id, st.session_state["user_id"])
    try:
        get_graph().checkpointer.delete_thread(f"web:{conversation_id}")
    except Exception as e:
        logger.warning(f"[delete_chat] 清理会话 checkpoint 失败（{conversation_id}）：{e}")
    if st.session_state.get("conversation_id") == conversation_id:
        # 删的是当前会话：切到最近一条，没有剩余则新建
        st.session_state["conversation_id"] = None
        _ensure_active_conversation()

def _active_title(messages) -> str | None:
    # 标题用用户原始文字（display），避免把图片描述/文件预览截进标题；纯附件占位文案不作标题
    for m in messages:
        if isinstance(m, HumanMessage):
            extra = m.additional_kwargs or {}
            text = (extra.get("display") or (m.content if isinstance(m.content, str) else "")).strip()
            if text and text not in (IMAGE_PLACEHOLDER, ATTACH_PLACEHOLDER):
                return text[:20] + ("…" if len(text) > 20 else "")
    return None

def _render_references(references: list[dict]) -> None:
    # RAG 命中片段折叠展示，默认收起
    with st.expander(f"参考资料（{len(references)} 条 RAG 命中片段）", expanded=False):
        for i, ref in enumerate(references, 1):
            st.markdown(f"**{i}. {ref.get('source', '未知')}**")
            st.caption(ref.get("snippet", ""))

# 如果没登录，显示登录框，并终止后续渲染
if st.session_state["user_id"] is None:
    with st.form("login_form"):
        st.subheader("请登录")
        st.caption("新用户需先注册，注册后才能登录。")
        username = st.text_input("请输入您的用户名:")
        password = st.text_input("请输入您的密码:", type="password")

        login_col, register_col = st.columns(2)
        with login_col:
            login_btn = st.form_submit_button("登录", use_container_width=True)
        with register_col:
            register_btn = st.form_submit_button("注册", use_container_width=True)

        if login_btn or register_btn:
            user_name = username.strip()
            if not user_name or not password:
                st.error("用户名和密码均不能为空！")
            elif register_btn:
                ok, err = register_user(user_name, password)
                if ok:
                    enter_chat(user_name, f"注册成功，你好 {user_name}！有什么能帮助你的？")
                else:
                    st.error(err)
            else:
                ok, err = verify_user(user_name, password)
                if ok:
                    enter_chat(user_name, f"你好 {user_name}！有什么能帮助你的？")
                else:
                    st.error(err)
    st.stop() # 重点：没登录时，停止运行下面的聊天代码

_ensure_active_conversation()

# --- 2. 聊天界面逻辑（登录后才会执行到这里） ---

with st.sidebar:
    st.write(f"当前登录: **{st.session_state['user_id']}**")
    if st.button("退出登录"):
        st.session_state["user_id"] = None
        st.session_state["conversation_id"] = None
        st.session_state["messages"] = []
        st.session_state.pop("last_uploaded", None) # 清空上传记录
        st.session_state.pop("last_work_upload", None)
        st.session_state.pop("chat_model_name", None)
        st.rerun()

    model_options = get_chat_model_options()
    if st.session_state.get("chat_model_name") not in model_options:
        st.session_state["chat_model_name"] = model_options[0]
    st.selectbox(
        "聊天模型",
        model_options,
        key="chat_model_name",
        help="作用于最终回答与子 Agent 任务执行；规划、审核、摘要仍使用配置里的小模型。",
    )

    st.divider()
    st.subheader("会话")
    st.button("新建对话", on_click=new_conversation, width="stretch")
    conversations = conversation_store.list_conversations(st.session_state["user_id"])
    if conversations:
        with st.container(height=240, border=False):
            for c in conversations:
                is_active = c["id"] == st.session_state.get("conversation_id")
                with st.container(horizontal=True, vertical_alignment="center"):
                    st.button(
                        c["title"],
                        key=f"conv_{st.session_state['user_id']}_{c['id']}",
                        on_click=switch_conversation,
                        args=(c["id"],),
                        width="stretch",
                        type="primary" if is_active else "secondary",
                    )
                    st.button(
                        "删除",
                        key=f"del_conv_{st.session_state['user_id']}_{c['id']}",
                        on_click=delete_chat,
                        args=(c["id"],),
                    )

    st.divider()
    st.subheader("知识库管理")
    uploaded_file = st.file_uploader(
        "上传 PDF、Word 或 TXT 文件",
        type=["pdf", "txt", "doc", "docx"],
        key=f"kb_uploader_{st.session_state.get('kb_uploader_reset', 0)}",
    )
    
    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        file_md5 = hashlib.md5(file_bytes).hexdigest()
        # 用户 + 文件名 + 内容哈希：换号或换内容都会重新入库，重复内容由后端去重
        upload_tag = f"{st.session_state['user_id']}_{uploaded_file.name}_{file_md5}"
        
        if st.session_state.get("last_uploaded") != upload_tag:
            with st.spinner("正在解析并存入向量数据库..."):
                try:
                    file_content = extract_text_from_bytes(uploaded_file.name, file_bytes)
                except Exception as e:
                    st.error(f"文件 {uploaded_file.name} 解析失败：{e}")
                else:
                    if file_content.strip():
                        # 调用 RAG 服务入库（相同内容自动跳过，同名文件自动替换旧版本）
                        result_msg = rag_service.load_document_from_text(
                            text=file_content, 
                            user_id=st.session_state["user_id"], 
                            source=uploaded_file.name,
                            file_md5=file_md5,
                        )
                        st.success(result_msg)
                    else:
                        st.warning(f"文件 {uploaded_file.name} 没有解析出有效文本内容，未入库。")
                st.session_state["last_uploaded"] = upload_tag

    kb_sources = rag_service.list_user_sources(st.session_state["user_id"])
    if kb_sources:
        with st.expander(f"知识库文件（{len(kb_sources)}）", expanded=False):
            for item in kb_sources:
                with st.container(horizontal=True, vertical_alignment="center"):
                    st.caption(f"{item['source']}（{item['chunks']} 个片段）")
                    st.button(
                        "删除",
                        key=f"del_kb_{st.session_state['user_id']}_{item['source']}",
                        on_click=delete_kb_source,
                        args=(item["source"],),
                    )

            st.divider()
            confirm_clear = st.checkbox("确认清空我的全部知识库", key="confirm_clear_kb")
            st.button(
                "清空我的知识库",
                disabled=not confirm_clear,
                on_click=clear_kb,
                width="stretch",
            )


    st.divider()
    st.subheader("文件处理")
    st.caption("上传文件后，在聊天中直接说出修改要求（如：把 xxx.txt 里的“广东”全部改成“广西”），AI 会直接修改本地文件。")

    work_file = st.file_uploader(
        "上传待处理文件（文本 / Word / PDF）",
        type=["txt", "md", "csv", "json", "py", "html", "xml", "yaml", "yml", "log", "doc", "docx", "pdf"],
        key=f"work_file_uploader_{st.session_state.get('work_uploader_reset', 0)}",
    )

    if work_file is not None:
        file_bytes = work_file.getvalue()
        # 仅在用户选择新文件时落盘，避免页面重跑时用旧文件覆盖 AI 已做的修改
        upload_tag = f"{st.session_state['user_id']}_{work_file.name}_{hashlib.md5(file_bytes).hexdigest()}"
        local_path = resolve_user_file(st.session_state["user_id"], work_file.name)
        if st.session_state.get("last_work_upload") != upload_tag or not os.path.exists(local_path):
            saved_path = save_uploaded_file(st.session_state["user_id"], work_file.name, file_bytes)
            st.session_state["last_work_upload"] = upload_tag
            st.success(f"已保存到本地：{saved_path}")

    user_files = list_user_uploaded_files(st.session_state["user_id"])
    if user_files:
        with st.expander(f"我的文件（{len(user_files)}）", expanded=True):
            uid = st.session_state["user_id"]
            for item in user_files:
                cache_key = f"file_cache_{uid}_{item['name']}"
                # 文件未修改时从缓存读取数据，避免重复 I/O
                if st.session_state.get(cache_key + "_mtime") != item["mtime"]:
                    try:
                        with open(item["path"], "rb") as f:
                            st.session_state[cache_key] = f.read()
                    except FileNotFoundError:
                        st.session_state.pop(cache_key, None)
                    st.session_state[cache_key + "_mtime"] = item["mtime"]

                file_data = st.session_state.get(cache_key)
                size_kb = item["size"] / 1024
                label_suffix = f"（{time.strftime('%m-%d %H:%M', time.localtime(item['mtime']))}）"
                with st.container(horizontal=True, vertical_alignment="center"):
                    if file_data is not None and item["size"] <= 5 * 1024 * 1024:
                        st.download_button(
                            f"下载 {item['name']} {label_suffix}",
                            data=file_data,
                            file_name=item["name"],
                            key=f"download_{uid}_{item['name']}",
                            width="stretch",
                        )
                    elif file_data is None:
                        st.warning(f"{item['name']}（文件不存在或读取失败）")
                    else:
                        st.caption(f"{item['name']}（{size_kb:.0f} KB，文件过大不提供在线下载）")
                    st.button(
                        "删除",
                        key=f"del_file_{uid}_{item['name']}",
                        on_click=delete_work_file,
                        args=(item["name"],),
                    )

# 渲染历史消息
for msg in st.session_state["messages"]:
    if isinstance(msg, HumanMessage):
        extra = msg.additional_kwargs or {}
        with st.chat_message("user"):
            for rel_name in extra.get("images", []):
                image_path = resolve_user_image(st.session_state["user_id"], rel_name)
                if os.path.exists(image_path):
                    st.image(image_path, width=300)
            st.write(extra.get("display") or (msg.content if isinstance(msg.content, str) else ""))
            if extra.get("files"):
                st.caption("附件：" + "、".join(extra["files"]))
    elif isinstance(msg, AIMessage):
        if getattr(msg, "tool_calls", None):
            continue  # 只渲染最终回复，跳过工具调用中间消息
        text = msg.content if isinstance(msg.content, str) else ""
        if text.strip():
            with st.chat_message("assistant"):
                st.write(text)
                refs = (msg.additional_kwargs or {}).get("references") or []
                if refs:
                    _render_references(refs)

chat_value = st.chat_input(
    accept_file="multiple",
    file_type=CHAT_FILE_TYPES,
    max_upload_size=7,  # MB，视觉接口对 data URI 有大小限制
)

if chat_value and (chat_value.text.strip() or chat_value.files):
    user_text = (chat_value.text or "").strip()

    saved_images = []
    saved_files = []
    file_notes = []
    for attached in chat_value.files or []:
        data = attached.getvalue()
        ext = os.path.splitext(attached.name)[1].lower()
        if ext in IMAGE_EXTS:
            saved_images.append(save_user_image(st.session_state["user_id"], attached.name, data))
        else:
            # 文档类附件同时保存到【文件处理】区，AI 可以用文件工具继续读取和修改
            save_uploaded_file(st.session_state["user_id"], attached.name, data)
            saved_files.append(attached.name)
            try:
                text = extract_text_from_bytes(attached.name, data)
            except Exception as e:
                file_notes.append(f"文件 {attached.name} 已保存到【文件处理】区，但内容解析失败：{e}")
            else:
                snippet = text[:CHAT_FILE_PREVIEW_CHARS]
                if len(text) > CHAT_FILE_PREVIEW_CHARS:
                    snippet += "\n……（内容过长，仅节选前部；完整内容可调用 read_uploaded_file 查看）"
                file_notes.append(f"文件 {attached.name} 已保存到【文件处理】区，内容如下：\n{snippet}")

    if saved_images and not saved_files:
        display_text = user_text or IMAGE_PLACEHOLDER
        content = user_text or "请查看我发送的图片"
    else:
        display_text = user_text or ATTACH_PLACEHOLDER
        content = user_text or "请查看我发送的附件"
    if file_notes:
        content += "\n\n" + "\n\n".join(f"> {n}" for n in file_notes)

    with st.chat_message("user"):
        for rel_name in saved_images:
            image_path = resolve_user_image(st.session_state["user_id"], rel_name)
            if os.path.exists(image_path):
                st.image(image_path, width=300)
        st.write(display_text)
        if saved_files:
            st.caption("附件：" + "、".join(saved_files))

    extra = {"display": display_text}
    if saved_images:
        extra["images"] = saved_images
    if saved_files:
        extra["files"] = saved_files
    user_msg = HumanMessage(content=content, additional_kwargs=extra)

    # 图片不在 UI 侧识别：交给图里的 intake 节点处理（生成描述并写入消息内容）
    pending_images = [resolve_user_image(st.session_state["user_id"], n) for n in saved_images]
    input_state = {"messages": [user_msg]}
    if pending_images:
        input_state["pending_images"] = pending_images

    graph = get_graph()
    config = _thread_config()
    context = _agent_context()

    answer_text = ""
    references = []
    step_count = 0
    ok = True
    with st.chat_message("assistant"):
        status_box = st.status("多 Agent 协作中...", expanded=True)
        answer_ph = st.empty()
        refs_ph = st.empty()
        try:
            for event in graph.stream(
                input_state, config, context=context, stream_mode="custom"
            ):
                if not isinstance(event, dict):
                    continue
                if event.get("type") == "step":
                    label = event.get("label")
                    if label:
                        step_count += 1
                        status_box.markdown(f"{step_count}. {label}")
                elif event.get("type") == "references":
                    references = event.get("items") or []
                elif event.get("type") == "token":
                    answer_text += event.get("text", "")
                    answer_ph.markdown(answer_text)
        except Exception as e:
            ok = False
            logger.error(f"[app] 生成回复失败：{e}")
            # 撤回本轮悬空的用户消息，避免下一轮出现连续两条用户消息
            try:
                cur = list((graph.get_state(config).values or {}).get("messages") or [])
                if cur and isinstance(cur[-1], HumanMessage) and getattr(cur[-1], "id", None):
                    graph.update_state(config, {"messages": [RemoveMessage(id=cur[-1].id)]})
            except Exception as rollback_err:
                logger.warning(f"[app] 回滚失败的用户消息出错：{rollback_err}")
            status_box.update(label="协作失败", state="error", expanded=True)
            st.error(f"生成回复失败：{e}")
        else:
            status_box.update(label=f"协作过程（{step_count} 步）", state="complete", expanded=False)
        if references:
            with refs_ph.container():
                _render_references(references)

    values = graph.get_state(config).values or {}
    messages = list(values.get("messages") or [])
    final_ai = messages[-1] if messages and isinstance(messages[-1], AIMessage) else None
    if (
        ok
        and final_ai is not None
        and not getattr(final_ai, "tool_calls", None)
        and isinstance(final_ai.content, str)
        and final_ai.content.strip()
    ):
        # 屏幕历史只追加不替换：compact 会把旧消息压缩出 checkpoint，若拿压缩后的短列表重绘，
        # 下一轮流式生成期间上一页多出的旧气泡会作为残留元素（发灰）显示在新消息下方。
        # 保留本轮已显示的旧消息，可保证每次重跑渲染的元素数不少于上一页、全部旧位置被覆盖。
        st.session_state["messages"] = list(st.session_state.get("messages") or []) + [
            user_msg,
            final_ai,
        ]
    if ok and not answer_text.strip():
        # 流式未捕获到文本时，从 checkpoint 取最终回答兜底显示
        last_ai = next(
            (m for m in reversed(messages)
             if isinstance(m, AIMessage) and not getattr(m, "tool_calls", None)
             and isinstance(m.content, str) and m.content.strip()),
            None,
        )
        if last_ai is not None:
            answer_ph.markdown(last_ai.content)
    conversation_store.touch_conversation(
        st.session_state["conversation_id"],
        st.session_state["user_id"],
        new_title=_active_title(messages),
    )
