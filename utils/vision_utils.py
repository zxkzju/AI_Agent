#图片理解：先把用户上传的图片交给 qwen3-vl-plus 生成文字描述，再由主模型基于描述回答
import base64
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from config_handler import rag_conf

# 与 QQ 端使用同一视觉模型（DashScope 兼容模式，复用 OPENAI_API_KEY 环境变量）
_vision_llm = ChatOpenAI(
    model=rag_conf["vision_model_name"],
    base_url=rag_conf["dashscope_base_url"],
)


def describe_image(data:bytes,mime_type:str,user_text:str="")->str:
    image_url=f"data:{mime_type};base64,{base64.b64encode(data).decode('ascii')}"
    instruction="请客观、详细地描述这张图片（主体、文字、场景、关键细节）。"
    if user_text:
        instruction+=f"用户随图发送的文字是：“{user_text}”，请重点描述与该问题相关的信息。"
    message=HumanMessage(content=[
        {"type":"text","text":instruction},
        {"type":"image_url","image_url":{"url":image_url}},
    ])
    return _vision_llm.invoke([message]).content.strip()
