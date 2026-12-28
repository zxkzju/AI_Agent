import os
import requests
import time
import uuid
from langchain.tools import tool, ToolRuntime
from langchain_openai import ChatOpenAI
from config_handler import agent_conf, rag_conf
from langchain_core.messages import SystemMessage
from rag_service import get_rag_service
from file_handler import (
    list_user_uploaded_files,
    read_user_uploaded_file,
    write_user_uploaded_file,
    replace_in_user_file,
)
from logger_handler import logger
from tavily import TavilyClient  

# ================= 1. 读取环境变量 =================
GAODE_KEY = os.getenv("GAODE_API_KEY")
DASHSCOPE_KEY = os.getenv("DASHSCOPE_API_KEY")
TAVILY_KEY=os.getenv("TAVILY_API_KEY")


def _runtime_user_id(runtime: ToolRuntime) -> str:
    """优先取运行上下文里的 user_id，兼容旧调用方经 configurable 传入。"""
    ctx = getattr(runtime, "context", None)
    if isinstance(ctx, dict) and ctx.get("user_id"):
        return ctx["user_id"]
    return (getattr(runtime, "config", None) or {}).get("configurable", {}).get("user_id", "default_user")


def _runtime_model(runtime: ToolRuntime) -> str | None:
    """运行上下文里用户选择的聊天模型，未选择时返回 None（由工厂取默认模型）。"""
    ctx = getattr(runtime, "context", None)
    if isinstance(ctx, dict):
        return ctx.get("model") or None
    return None


# ================= 2. 高德天气相关函数 =================
def get_weather_gaode(city_adcode: str, extensions="base"):
    url = "https://restapi.amap.com/v3/weather/weatherInfo"
    params = {
        "key": GAODE_KEY,  
        "city": city_adcode,
        "extensions": extensions
    }
    resp = requests.get(url, params=params, timeout=10)
    return resp.json()

def city_name_to_adcode(city_name: str):
    url = "https://restapi.amap.com/v3/config/district"
    params = {
        "key": GAODE_KEY,  
        "keywords": city_name,
        "subdistrict": 0,
        "output": "json"
    }
    resp = requests.get(url, params=params, timeout=10)
    data = resp.json()
    if data.get("status") != "1":
        return None
    districts = data.get("districts", [])
    if not districts:
        return None
    return districts[0].get("adcode")

@tool(description="查询国内城市实况天气")
def get_weather(city_name: str) -> str:
    city_adcode = city_name_to_adcode(city_name)
    if city_adcode is None:
        return f"抱歉，无法识别城市：{city_name}" # 必须 return 防崩溃

    data = get_weather_gaode(city_adcode, extensions="base")
    if data.get("status") != "1" or data.get("infocode") != "10000":
        return f"天气查询失败，接口返回：{data.get('info', '未知错误')}" # 必须 return

    lives = data.get("lives", [])
    if not lives:
        return f"抱歉，暂未获取到该地区天气数据。" # 必须 return 防 IndexError

    live = lives[0]
    province = live["province"]
    city = live["city"]
    weather = live["weather"]
    temp = live["temperature"]
    wind_dir = live["winddirection"]
    wind_power = live["windpower"]
    humidity = live["humidity"]
    report_time = live["reporttime"]

    return (
        f"【{province}{city} 实时天气】\n"
        f"天气：{weather}，温度：{temp}℃，湿度：{humidity}%\n"
        f"风向风力：{wind_dir}风 {wind_power}级\n"
        f"数据更新时间：{report_time}"
    )

@tool(description="获取用户所在城市与城市编码")
def get_local_city() -> dict:
    url = "https://restapi.amap.com/v3/ip"
    try:
        resp = requests.get(url, params={"key": GAODE_KEY}, timeout=10) # 加 Key
        data = resp.json()
        if data.get("status") != "1":
            return {}
        return {
            "province": data["province"],
            "city": data["city"],
            "adcode": data["adcode"]
        }
    except Exception as e:
        logger.error(f"获取用户所在城市失败：{str(e)}")
        return {} # 加 return

# ================= 3. 其他工具 =================
@tool(response_format="content_and_artifact", description="从当前用户的专属向量检索库中检索参考资料")
def rag_summarize(query: str, runtime: ToolRuntime):
    user_id = _runtime_user_id(runtime)
    if not query or not query.strip():
        return "查询内容为空，请先提供要检索的关键词。", {"references": []}
    answer, references = get_rag_service().rag_summarize(
        query, user_id=user_id, model_name=_runtime_model(runtime)
    )
    return answer, {"references": references}

tavily_client = TavilyClient(api_key=TAVILY_KEY)

@tool(description="当你不确定答案、或问题涉及实时信息时，使用此工具搜索网络")
def web_search(query: str) -> str:
    max_retries = 2
    for attempt in range(max_retries + 1):
        try:
            results = tavily_client.search(query, max_results=1,search_depth='basic')
            return "\n".join([r["content"] for r in results["results"]])
        except Exception as e:
            error_msg = str(e)
            is_connection_error = any(kw in error_msg.lower() for kw in 
                ["connection aborted", "remote disconnected", "connection reset", "timeout"])
            if is_connection_error and attempt < max_retries:
                logger.warning(f"Tavily 连接失败，第 {attempt + 1} 次重试：{error_msg}")
                time.sleep(1 * (attempt + 1))
                continue
            logger.error(f"Tavily 搜索最终失败：{error_msg}")
            return f"搜索暂时不可用：{error_msg}"

# ================= 4. 长期记忆工具 =================
MEMORY_FETCH_LIMIT = int(agent_conf.get("memory_fetch_limit", 50))
MEMORY_COMPRESS_THRESHOLD = int(agent_conf.get("memory_compress_threshold", 10))
MEMORY_COMPRESS_BATCH = int(agent_conf.get("memory_compress_batch", 5))

compressor_llm = ChatOpenAI(
    model=rag_conf["ys_chat_model_name"],
    base_url=rag_conf["maas_base_url"],
)

@tool(description="将用户透露的重要信息保存到长期记忆中。")
def save_memory(content: str, category: str, runtime: ToolRuntime) -> str:
    assert runtime.store is not None
    user_id = _runtime_user_id(runtime)
    items = runtime.store.search((user_id, "memories"), limit=MEMORY_FETCH_LIMIT)
    
    if len(items) >= MEMORY_COMPRESS_THRESHOLD:
        try:
            # search 按 updated_at 倒序返回，这里取最早的若干条合并
            old_items = sorted(items, key=lambda it: it.updated_at)[:MEMORY_COMPRESS_BATCH]
            old_text = "\n".join([f"- {item.value.get('content', '')}" for item in old_items])
            
            prompt = f"你是一个记忆压缩助手。请将以下关于该用户的碎片化记忆，合并成一段精炼的、不超过 150 字的总结。要求：保留所有核心事实，去除冗余。直接输出总结内容。碎片记忆：{old_text}"
            response = compressor_llm.invoke([SystemMessage(content=prompt)])
            compressed_content = response.content
            
            for item in old_items:
                runtime.store.delete((user_id, "memories"), item.key)
                
            summary_key = f"summary_{str(uuid.uuid4())[:8]}"
            runtime.store.put((user_id, "memories"), summary_key, {
                "content": f"【记忆总结】：{compressed_content}",
                "category": "综合记忆"
            })
            logger.info(f"=== 用户 {user_id} 的记忆已成功压缩合并 ===")
            
        except Exception as e:
            logger.error(f"记忆压缩失败: {e}，将跳过压缩直接保存新记忆。")
    
    unique_key = str(uuid.uuid4())
    runtime.store.put((user_id, "memories"), unique_key, {
        "content": content,
        "category": category
    })
    
    return f"已记住：{content}"

# ================= 5. 文件处理工具（直接读写用户本地文件） =================
@tool(description="列出当前用户上传到【文件处理】区的文件。用户要求查看或修改上传文件时，先调用此工具确认文件名。")
def list_uploaded_files(runtime: ToolRuntime) -> str:
    user_id = _runtime_user_id(runtime)
    files = list_user_uploaded_files(user_id)
    if not files:
        return "当前用户还没有上传任何可编辑的文件。请提示用户先上传文件（Web 端在侧边栏【文件处理】区上传）。"

    lines = [
        f"- {item['name']}（{item['size']} 字节，最后修改：{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(item['mtime']))}）"
        for item in files
    ]
    return "当前用户已上传的文件如下：\n" + "\n".join(lines)

@tool(description="读取用户上传文件的文本内容（支持文本文件、Word .docx/.doc、PDF，PDF 提取的是纯文本）。修改文件前必须先调用此工具核对原文，以保证替换内容与原文完全一致。")
def read_uploaded_file(filename: str, runtime: ToolRuntime) -> str:
    user_id = _runtime_user_id(runtime)
    try:
        text = read_user_uploaded_file(user_id, filename)
    except FileNotFoundError:
        return f"文件 {filename} 不存在，请先调用 list_uploaded_files 查看可编辑的文件。"
    except ValueError as e:
        return f"读取失败：{str(e)}"

    if text == "":
        return f"文件 {filename} 是空文件。"

    line_count = text.count("\n") + 1
    return f"文件 {filename}（共约 {line_count} 行）的内容如下：\n{text}"

@tool(description="在用户上传的文件中把 old_text 精确替换为 new_text，并直接写回本地文件（支持文本文件、Word .docx/.doc、PDF，PDF 会按纯文本重建版式）。old_text 必须与原文完全一致（包括空格和换行），不确定原文时先调用 read_uploaded_file。")
def replace_in_uploaded_file(filename: str, old_text: str, new_text: str, runtime: ToolRuntime) -> str:
    user_id = _runtime_user_id(runtime)
    if not old_text:
        return "替换失败：old_text 不能为空，请提供需要被替换的原文。"
    if old_text == new_text:
        return "替换失败：old_text 与 new_text 相同，文件内容没有变化。"

    try:
        count, note = replace_in_user_file(user_id, filename, old_text, new_text)
    except FileNotFoundError:
        return f"文件 {filename} 不存在，请先调用 list_uploaded_files 查看可编辑的文件。"
    except ValueError as e:
        return f"替换失败：{str(e)}"
    except Exception as e:
        return f"替换失败：{str(e)}"

    if count == 0:
        return "替换失败：文件里没有找到与 old_text 完全一致的文本。请先调用 read_uploaded_file 核对原文（空格、换行、标点必须完全一致）。"

    return f"已替换 {count} 处并直接写回本地文件。{note}"

@tool(description="用完整的新内容整体覆盖用户上传的文件（文件不存在时新建到本地），直接写入磁盘。支持文本文件、Word .docx、PDF（.pdf/.docx 按纯文本重建，原版式会丢失）。只有需要大范围重写整篇文件时才使用，局部修改优先用 replace_in_uploaded_file。")
def write_uploaded_file(filename: str, content: str, runtime: ToolRuntime) -> str:
    user_id = _runtime_user_id(runtime)
    try:
        filepath = write_user_uploaded_file(user_id, filename, content)
    except ValueError as e:
        return f"写入失败：{str(e)}"
    return f"文件已写入本地：{filepath}（共 {len(content)} 字符）"
