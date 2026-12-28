#总结服务：用户提问，搜索参考资料，将提问与参考资料交给模型，让模型总结回复

import threading
from vector_store import VectorStoreService
from prompt_loader import load_rag_prompt
from langchain_core.prompts import PromptTemplate
from factory import get_chat_model
from langchain_core.output_parsers import StrOutputParser
from config_handler import chroma_conf
from logger_handler import logger


def _snippet(text: str, limit: int = 160) -> str:
    s = " ".join(str(text or "").split())
    return s if len(s) <= limit else s[:limit] + "…"


class RagSummarizeService(object):
    def __init__(self):
        self.vector_store_service = VectorStoreService()
        self.prompt_text = load_rag_prompt()
        self.prompt_template = PromptTemplate.from_template(self.prompt_text)
    
    def load_document_from_text(self, text: str, user_id: str, source: str = "user_upload", file_md5: str | None = None):
        # 【修复】调用 VectorStoreService 里面真正的入库方法
        result = self.vector_store_service.add_user_text(
            text=text, 
            user_id=user_id, 
            source=source,
            file_md5=file_md5,
        )
        if result["status"] == "duplicate":
            existing = "、".join(result["existing"])
            return f"相同内容已在知识库中（{existing}），本次跳过重复入库。"
        if result["status"] == "empty":
            return f"文件 {source} 没有解析出有效文本，未入库。"
        if result["replaced"]:
            return f"文件 {source} 已更新，旧版本已替换，共入库 {result['chunks']} 个片段。"
        return f"文件 {source} 已成功入库，共 {result['chunks']} 个片段。"

    def list_user_sources(self, user_id: str) -> list[dict]:
        return self.vector_store_service.list_user_sources(user_id)

    def delete_user_source(self, user_id: str, source: str) -> int:
        return self.vector_store_service.delete_user_source(user_id, source)

    def clear_user_documents(self, user_id: str) -> int:
        return self.vector_store_service.clear_user_documents(user_id)

    def retriever_docs(self, query: str, user_id: str):
        """从底层 Chroma 检索，强制按 user_id 过滤；检索失败返回空列表，绝不退回无过滤检索"""
        try:
            return self.vector_store_service.vector_store.similarity_search(
                query=query,
                k=chroma_conf["k"],
                filter={"user_id": user_id},  # 核心过滤条件
            )
        except Exception as e:
            logger.error(f"按 user_id 过滤的检索失败，返回空结果（不退回无过滤检索）: {e}")
            return []

    def rag_summarize(self, query: str, user_id: str, model_name: str | None = None) -> tuple[str, list[dict]]:
        """检索并总结，返回 (总结文本, RAG 命中参考资料 [{"source", "snippet"}])"""
        context_docs = self.retriever_docs(query, user_id=user_id)
        if not context_docs:
            return "在你的专属知识库中没有找到相关参考资料。", []

        context = ""
        references = []
        for idx, doc in enumerate(context_docs, 1):
            context += f"【参考资料{idx}】：{doc.page_content} | 参考元数据：{doc.metadata}\n"
            references.append({
                "source": str(doc.metadata.get("source", "未知")),
                "snippet": _snippet(doc.page_content),
            })

        chain = self.prompt_template | get_chat_model(model_name) | StrOutputParser()
        answer = chain.invoke(
            {
                "input": query,
                "context": context,
            }
        )
        return answer, references


_rag_service = None
_rag_lock = threading.Lock()


def get_rag_service() -> RagSummarizeService:
    """全局唯一的 RAG 服务单例（Web、工具共用，避免重复加载嵌入模型）"""
    global _rag_service
    if _rag_service is None:
        with _rag_lock:
            if _rag_service is None:
                _rag_service = RagSummarizeService()
    return _rag_service
