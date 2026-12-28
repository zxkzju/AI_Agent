#图片理解：先把用户上传的图片交给 qwen3-vl-plus 生成文字描述，再由主模型基于描述回答
import base64
import mimetypes
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from config_handler import rag_conf

# 与 QQ 端使用同一视觉模型（DashScope 兼容模式，复用 OPENAI_API_KEY 环境变量）
_vision_llm = ChatOpenAI(
    model=rag_conf["vision_model_name"],
    base_url=rag_conf["dashscope_base_url"],
)


def _describe(image_url:str,user_text:str="")->str:
    instruction="请客观、详细地描述这张图片（主体、文字、场景、关键细节）。"
    if user_text:
        instruction+=f"用户随图发送的文字是：“{user_text}”，请重点描述与该问题相关的信息。"
    message=HumanMessage(content=[
        {"type":"text","text":instruction},
        {"type":"image_url","image_url":{"url":image_url}},
    ])
    return _vision_llm.invoke([message]).content.strip()


def describe_image(data:bytes,mime_type:str,user_text:str="")->str:
    image_url=f"data:{mime_type};base64,{base64.b64encode(data).decode('ascii')}"
    return _describe(image_url,user_text)


def describe_image_source(source:str,user_text:str="")->str:
    """source 可以是 http(s) URL（QQ 图片）或本地文件路径（Web 上传图片）。"""
    if source.startswith(("http://","https://")):
        return _describe(source,user_text)
    mime_type=mimetypes.guess_type(source)[0] or "image/png"
    with open(source,"rb") as f:
        data=f.read()
    return describe_image(data,mime_type,user_text)
