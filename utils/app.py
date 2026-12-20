import streamlit as st
import hashlib
import os
import time
from langgraph.store.postgres import PostgresStore
from db import get_pool
from react_agent import ReactAgent
from memory_utils import summarize_history
from rag_service import RagSummarizeService 
from file_handler import (
    save_uploaded_file,
    list_user_uploaded_files,
    resolve_user_file,
    delete_user_uploaded_file,
    save_user_image,
    resolve_user_image,
    extract_text_from_bytes,
)
from vision_utils import describe_image
from user_store import register_user, verify_user
import conversation_store

CHAT_FILE_PREVIEW_CHARS = 8000
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")
CHAT_FILE_TYPES = ["png", "jpg", "jpeg", "webp", "pdf", "doc", "docx", "txt", "md"]

# 初始化 RAG 服务（缓存，避免重复加载模型）
@st.cache_resource
def get_rag_service():
    return RagSummarizeService()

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

if "summary" not in st.session_state:
    st.session_state["summary"] = "无前情提要。"

# --- Agent（复用共享连接池，进程内只构建一次） ---
@st.cache_resource
def get_agent():
    store = PostgresStore(get_pool())
    store.setup()
    return ReactAgent(store=store)

st.title("智能回复系统")
st.divider()

# --- 1. 登录/注册逻辑 ---
if "user_id" not in st.session_state:
    st.session_state["user_id"] = None
if "messages" not in st.session_state:
    st.session_state["messages"] = []

def _load_conversation(conv: dict):
    st.session_state["conversation_id"] = conv["id"]
    st.session_state["messages"] = conv["messages"]
    st.session_state["summary"] = conv["summary"]

def _ensure_active_conversation(greeting: str | None = None):
    # 没有激活会话时恢复最近一次会话，没有历史则新建（兼容热重载后 session 丢失的情况）
    if st.session_state.get("conversation_id") is not None:
        return
    user = st.session_state["user_id"]
    convs = conversation_store.list_conversations(user)
    if convs:
        _load_conversation(conversation_store.get_conversation(convs[0]["id"], user))
    else:
        _load_conversation(conversation_store.create_conversation(user, greeting or f"你好 {user}！有什么能帮助你的？"))

def enter_chat(user_name: str, greeting: str):
    st.session_state["user_id"] = user_name
    st.session_state["conversation_id"] = None
    _ensure_active_conversation(greeting)
    st.rerun() # 刷新页面进入聊天

def new_conversation():
    user = st.session_state["user_id"]
    _load_conversation(conversation_store.create_conversation(user, f"你好 {user}！有什么能帮助你的？"))

def switch_conversation(conversation_id: int):
    conv = conversation_store.get_conversation(conversation_id, st.session_state["user_id"])
    if conv:
        _load_conversation(conv)

def delete_chat(conversation_id: int):
    conversation_store.delete_conversation(conversation_id, st.session_state["user_id"])
    if st.session_state.get("conversation_id") == conversation_id:
        # 删的是当前会话：切到最近一条，没有剩余则新建
        st.session_state["conversation_id"] = None
        _ensure_active_conversation()

def _save_conversation():
    msgs = st.session_state["messages"]
    # 标题用用户原始文字（display），避免把注入的图片描述截进标题
    first_user = next((m.get("display", m["content"]) for m in msgs if m["role"] == "user"), None)
    title = None
    if first_user:
        title = first_user[:20] + ("…" if len(first_user) > 20 else "")
    conversation_store.update_conversation(
        st.session_state["conversation_id"],
        st.session_state["user_id"],
        messages=msgs,
        summary=st.session_state["summary"],
        new_title=title,
    )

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
        st.session_state["summary"] = "无前情提要。" # 清空摘要
        st.session_state.pop("last_uploaded", None) # 清空上传记录
        st.session_state.pop("last_work_upload", None)
        st.rerun()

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
                cached_mtime = st.session_state.get(cache_key + "_mtime")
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
    with st.chat_message(msg["role"]):
        for rel_name in msg.get("images", []):
            image_path = resolve_user_image(st.session_state["user_id"], rel_name)
            if os.path.exists(image_path):
                st.image(image_path, width=300)
        st.write(msg.get("display", msg["content"]))
        if msg.get("files"):
            st.caption("附件：" + "、".join(msg["files"]))

chat_value = st.chat_input(
    accept_file="multiple",
    file_type=CHAT_FILE_TYPES,
    max_upload_size=7,  # MB，视觉接口对 data URI 有大小限制
)

if chat_value and (chat_value.text.strip() or chat_value.files):
    user_text = (chat_value.text or "").strip()

    saved_images = []
    saved_files = []
    image_descs = []
    file_notes = []
    for attached in chat_value.files or []:
        data = attached.getvalue()
        ext = os.path.splitext(attached.name)[1].lower()
        if ext in IMAGE_EXTS:
            saved_images.append(save_user_image(st.session_state["user_id"], attached.name, data))
            with st.spinner(f"正在识别图片 {attached.name}..."):
                try:
                    image_descs.append(describe_image(data, attached.type or "image/png", user_text))
                except Exception as e:
                    st.warning(f"图片 {attached.name} 识别失败：{e}")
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
        display_text = user_text or "（发送了图片）"
        content = user_text or "请查看我发送的图片"
    else:
        display_text = user_text or "（发送了附件）"
        content = user_text or "请查看我发送的附件"
    if image_descs:
        content += "\n\n" + "\n\n".join(f"> 图片描述：{d}" for d in image_descs)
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

    user_msg = {"role": "user", "content": content, "display": display_text}
    if saved_images:
        user_msg["images"] = saved_images
    if saved_files:
        user_msg["files"] = saved_files
    st.session_state["messages"].append(user_msg)

    # 【对话压缩逻辑】
    if len(st.session_state["messages"]) >= 10:
        # 取出最老的 8 条（不包含当前的 prompt）
        old_messages = st.session_state["messages"][:-2][:8]
        if old_messages:
            old_text = "\n".join([f"{m['role']}: {m['content']}" for m in old_messages])
            combined_text = f"之前的摘要：{st.session_state['summary']}\n\n最近对话：\n{old_text}"
            
            new_summary = summarize_history(combined_text)
            st.session_state["summary"] = new_summary
            
            # 砍掉最老的 8 条，保留后面的（包括当前的 prompt）
            st.session_state["messages"] = st.session_state["messages"][8:]

    ai_res_list = []

    with st.spinner("AI思考中"):
        agent = get_agent()
        re_stream = agent.execute_stream(
            content, 
            user_id=st.session_state["user_id"],
            history=st.session_state["messages"],
            summary=st.session_state["summary"]
        )

        def capture(generator, cache_list):
            for chunk in generator:
                cache_list.append(chunk)
                yield from chunk

        with st.chat_message("assistant"):
            st.write_stream(capture(re_stream, ai_res_list))

    full_response = ai_res_list[-1] if ai_res_list else "抱歉，生成回答失败。"
    st.session_state["messages"].append({"role": "assistant", "content": full_response})
    _save_conversation()
    st.rerun()


    
