from abc import ABC,abstractmethod
from typing import Optional
from langchain_core.embeddings import Embeddings
from langchain_openai import ChatOpenAI
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_community.embeddings import DashScopeEmbeddings
from config_handler import rag_conf


class BaseModelFactory(ABC):
    @abstractmethod
    def generator(self)->Optional[Embeddings | BaseChatModel]:
        pass


_chat_models: dict[str, ChatOpenAI] = {}


def get_chat_model(model_name: str | None = None) -> ChatOpenAI:
    """按名称获取聊天模型（带缓存），不传名称时用配置里的默认主模型。"""
    name = model_name or rag_conf["chat_model_name"]
    if name not in _chat_models:
        _chat_models[name] = ChatOpenAI(model=name, base_url=rag_conf["maas_base_url"])
    return _chat_models[name]


def get_chat_model_options() -> list[str]:
    """侧边栏可选的聊天模型列表，默认主模型始终排第一个。"""
    options = [str(m).strip() for m in (rag_conf.get("chat_model_options") or []) if str(m).strip()]
    default = rag_conf["chat_model_name"]
    if default not in options:
        options.insert(0, default)
    return options


class EmbeddingsFactory(BaseModelFactory):
    def generator(self)->Optional[Embeddings | BaseChatModel]:
        return DashScopeEmbeddings(model=rag_conf["embedding_model_name"])


chat_model = get_chat_model()
embed_model = EmbeddingsFactory().generator()
