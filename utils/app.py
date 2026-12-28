import streamlit as st
import hashlib
import os
import time
import uuid
from langchain_core.messages import AIMessage, HumanMessage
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
from conversation_store import IMAGE_PLACEHOLDER, ATTACH_PLACEHOLDER
from run_manager import runs, pending_map

CHAT_FILE_PREVIEW_CHARS = 8000
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")
CHAT_FILE_TYPES = ["png", "jpg", "jpeg", "webp", "pdf", "doc", "docx", "txt", "md"]

# 等待 AI 回复期间的三点跳动动画（CSS 动画在前端运行，脚本阻塞时也能持续播放）
TYPING_HTML = """
<style>
@keyframes lg-typing-bounce {
  0%, 80%, 100% { transform: translateY(0); opacity: 0.35; }
  40% { transform: translateY(-5px); opacity: 1; }
}
.lg-typing { display: inline-flex; align-items: center; gap: 5px; padding: 4px 2px; }
.lg-typing .dot { width: 8px; height: 8px; border-radius: 50%; background: currentColor; animation: lg-typing-bounce 1.2s infinite ease-in-out; }
.lg-typing .dot:nth-child(2) { animation-delay: 0.15s; }
.lg-typing .dot:nth-child(3) { animation-delay: 0.3s; }
.lg-typing .typing-text { margin-left: 6px; font-size: 0.9rem; opacity: 0.75; }
</style>
<div class="lg-typing">
  <span class="dot"></span><span class="dot"></span><span class="dot"></span>
  <span class="typing-text">AI 正在思考…</span>
</div>
"""

# 侧边栏会话标题旁的「生成中」小圆点动画
SIDEBAR_BUSY_HTML = """
<style>
@keyframes lg-busy-bounce {
  0%, 80%, 100% { transform: translateY(0); opacity: 0.35; }
  40% { transform: translateY(-4px); opacity: 1; }
}
.lg-busy { display: inline-flex; align-items: center; gap: 3px; padding: 0 2px; }
.lg-busy i { width: 6px; height: 6px; border-radius: 50%; background: #ff4b4b; animation: lg-busy-bounce 1.2s infinite ease-in-out; }
.lg-busy i:nth-child(2) { animation-delay: 0.15s; }
.lg-busy i:nth-child(3) { animation-delay: 0.3s; }
</style>
<span class="lg-busy"><i></i><i></i><i></i></span>
"""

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
    st.session_state.pop("last_steps", None)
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
    runs.cancel(f"web:{conversation_id}")  # 该会话若在后台生成中，先叫停
    conversation_store.delete_conversation(conversation_id, st.session_state["user_id"])
    try:
        get_graph().checkpointer.delete_thread(f"web:{conversation_id}")
    except Exception as e:
        logger.warning(f"[delete_chat] 清理会话 checkpoint 失败（{conversation_id}）：{e}")
    if st.session_state.get("conversation_id") == conversation_id:
        # 删的是当前会话：切到最近一条，没有剩余则新建
        st.session_state["conversation_id"] = None
        _ensure_active_conversation()

def _render_references(references: list[dict]) -> None:
    # RAG 命中片段折叠展示，默认收起
    with st.expander(f"参考资料（{len(references)} 条 RAG 命中片段）", expanded=False):
        for i, ref in enumerate(references, 1):
            st.markdown(f"**{i}. {ref.get('source', '未知')}**")
            st.caption(ref.get("snippet", ""))

def _sync_screen_messages(config: dict) -> list:
    # 屏幕历史只追加不替换：把 checkpoint 里新出现的消息（后台完成的回复）追加进来，
    # 并裁掉已回滚（失败撤回）的尾部消息。若拿压缩/重建后的列表重绘，旧气泡会作为残留元素发灰显示。
    state_msgs = list((get_graph().get_state(config).values or {}).get("messages") or [])
    state_ids = {getattr(m, "id", None) for m in state_msgs}
    cur = list(st.session_state.get("messages") or [])
    cur_ids = {getattr(m, "id", None) for m in cur}
    for m in state_msgs:
        mid = getattr(m, "id", None)
        if mid not in cur_ids:
            cur.append(m)
            cur_ids.add(mid)
    while cur and getattr(cur[-1], "id", None) not in state_ids:
        cur.pop()
    return cur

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
    pending = pending_map([f"web:{c['id']}" for c in conversations])
    # 没等到回复的会话（等待时切走/刷新打断的）：统一切到后台自动补完，不再依赖当前打开哪个会话
    auto_context = _agent_context()
    for c in conversations:
        tid = f"web:{c['id']}"
        if tid in pending:
            runs.start_resume(tid, {"configurable": {"thread_id": tid}}, auto_context, st.session_state["user_id"], pending[tid])
    if conversations:
        with st.container(height=240, border=False):
            for c in conversations:
                tid = f"web:{c['id']}"
                is_active = c["id"] == st.session_state.get("conversation_id")
                busy = runs.is_running(tid)
                with st.container(horizontal=True, vertical_alignment="center"):
                    st.button(
                        c["title"],
                        key=f"conv_{st.session_state['user_id']}_{c['id']}",
                        on_click=switch_conversation,
                        args=(c["id"],),
                        width="stretch",
                        type="primary" if is_active else "secondary",
                    )
                    if busy:
                        st.markdown(SIDEBAR_BUSY_HTML, unsafe_allow_html=True)
                    elif tid in pending and runs.is_failed(tid, pending[tid]):
                        st.markdown("⚠️")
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

# --- 当前会话：对齐屏幕历史 + 消费后台任务结果 ---
active_thread = f"web:{st.session_state['conversation_id']}"
active_run = runs.get(active_thread)
snap = active_run.snapshot() if active_run is not None else None
if snap is None or snap["status"] != "running":
    # 没有生成中的任务时才读 checkpoint 对齐（运行中 checkpoint 可能带未提交的中间写入）
    st.session_state["messages"] = _sync_screen_messages(_thread_config())
live_snap = None
if snap is not None:
    if snap["status"] == "done":
        messages = st.session_state["messages"]
        last_ai = messages[-1] if messages and isinstance(messages[-1], AIMessage) else None
        if last_ai is not None and snap["steps"] and not getattr(last_ai, "tool_calls", None):
            # 记住刚完成这一轮的协作步骤，折叠展示在对应回答上
            st.session_state["last_steps"] = {
                "conv_id": st.session_state["conversation_id"],
                "msg_id": getattr(last_ai, "id", None),
                "steps": snap["steps"],
            }
        runs.discard(active_thread)
    elif snap["status"] == "running":
        live_snap = snap
    else:  # error
        st.session_state.pop("last_steps", None)
        live_snap = snap
        runs.discard(active_thread)

# 渲染历史消息
last_steps = st.session_state.get("last_steps") or {}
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
                step_list = None
                if (
                    last_steps.get("conv_id") == st.session_state["conversation_id"]
                    and getattr(msg, "id", None) == last_steps.get("msg_id")
                ):
                    step_list = last_steps.get("steps")
                if step_list:
                    with st.expander(f"协作过程（{len(step_list)} 步）", expanded=False):
                        st.markdown("\n".join(f"{i}. {s}" for i, s in enumerate(step_list, 1)))
                st.write(text)
                refs = (msg.additional_kwargs or {}).get("references") or []
                if refs:
                    _render_references(refs)

# 后台生成中的实时气泡（数据来自后台线程快照，脚本重跑不会打断生成）
if live_snap is not None and live_snap["status"] == "running":
    with st.chat_message("assistant"):
        status_box = st.status("多 Agent 协作中...", expanded=True)
        for i, label in enumerate(live_snap["steps"], 1):
            status_box.markdown(f"{i}. {label}")
        if live_snap["answer_text"]:
            st.markdown(live_snap["answer_text"])
        else:
            st.markdown(TYPING_HTML, unsafe_allow_html=True)
        if live_snap["references"]:
            _render_references(live_snap["references"])
elif live_snap is not None and live_snap["status"] == "error":
    with st.chat_message("assistant"):
        st.error(f"生成回复失败：{live_snap['error']}")

chat_value = st.chat_input(
    accept_file="multiple",
    file_type=CHAT_FILE_TYPES,
    max_upload_size=7,  # MB，视觉接口对 data URI 有大小限制
)

if chat_value and (chat_value.text.strip() or chat_value.files):
    if runs.is_running(active_thread):
        st.warning("上一条回复还在生成中，请稍候再发送")
        st.stop()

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

    extra = {"display": display_text}
    if saved_images:
        extra["images"] = saved_images
    if saved_files:
        extra["files"] = saved_files
    user_msg = HumanMessage(content=content, additional_kwargs=extra, id=str(uuid.uuid4()))

    # 新消息立刻进屏幕历史，生成交给后台线程：切换会话/刷新页面都不会打断，完成后由轮询同步结果
    st.session_state["messages"] = list(st.session_state.get("messages") or []) + [user_msg]
    st.session_state.pop("last_steps", None)
    # 图片不在 UI 侧识别：交给图里的 intake 节点处理（生成描述并写入消息内容）
    pending_images = [resolve_user_image(st.session_state["user_id"], n) for n in saved_images]
    input_state = {"messages": [user_msg]}
    if pending_images:
        input_state["pending_images"] = pending_images
    runs.start_new(active_thread, input_state, _thread_config(), _agent_context(), st.session_state["user_id"])
    st.rerun()

# 轮询后台进度：任务状态或未回复会话有变化时触发整页重跑（侧边栏动画与当前会话实时刷新）
def _progress_signature(pending_now: dict) -> tuple:
    return (runs.signature(), tuple(sorted((t, m or "") for t, m in pending_now.items())))

@st.fragment(run_every=0.5)
def _watch_progress(sig):
    if st.session_state.get("user_id") is None:
        return
    convs = conversation_store.list_conversations(st.session_state["user_id"])
    current = _progress_signature(pending_map([f"web:{c['id']}" for c in convs]))
    if current != sig:
        st.rerun(scope="app")

_watch_progress(_progress_signature(pending))
