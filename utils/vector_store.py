from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from chromadb.config import Settings
from collections import Counter
from config_handler import chroma_conf
from factory import embed_model
from path_tool import get_abs_path
from logger_handler import logger
from langchain_core.documents import Document


class VectorStoreService(object):
    def __init__(self):
        self.vector_store=Chroma(
            collection_name=chroma_conf["collection_name"],
            embedding_function=embed_model,
            persist_directory=get_abs_path(chroma_conf["persist_directory"]),
            client_settings=Settings(anonymized_telemetry=False),
        )
        self.spliter=RecursiveCharacterTextSplitter(
            chunk_size=chroma_conf["chunk_size"],
            chunk_overlap=chroma_conf["chunk_overlap"],
            separators=chroma_conf["separators"],
            length_function=len,
        )
    

    def _get_user_chunks(self, user_id: str, extra_where: dict | None = None) -> dict:
        where = {"user_id": user_id}
        if extra_where:
            where = {"$and": [{"user_id": user_id}, extra_where]}
        return self.vector_store.get(where=where, include=["metadatas"])

    def add_user_text(self, text: str, user_id: str, source: str = "user_upload", file_md5: str | None = None) -> dict:
        """用户上传文本入库：相同内容（md5）跳过；同名文件先删旧版本再写入"""
        try:
            if file_md5:
                existing = self._get_user_chunks(user_id, {"file_md5": file_md5})
                existing_sources = sorted({
                    m.get("source", "未知") for m in (existing.get("metadatas") or []) if m
                })
                if existing_sources:
                    return {"status": "duplicate", "source": source, "chunks": 0, "replaced": 0, "existing": existing_sources}

            metadata = {"source": source, "user_id": user_id}
            if file_md5:
                metadata["file_md5"] = file_md5
            doc = Document(page_content=text, metadata=metadata)
            split_docs = self.spliter.split_documents([doc])
            if not split_docs:
                return {"status": "empty", "source": source, "chunks": 0, "replaced": 0}

            # 确认新内容有效后再删旧版本，避免空文本把已有文件删掉
            replaced = self.delete_user_source(user_id, source)
            self.vector_store.add_documents(split_docs)
            logger.info(f"用户 {user_id} 上传的文件 {source} 入库成功，共 {len(split_docs)} 个切片（替换旧切片 {replaced} 个）")
            return {"status": "added", "source": source, "chunks": len(split_docs), "replaced": replaced}
        except Exception as e:
            logger.error(f"用户 {user_id} 上传文件 {source} 入库失败: {e}", exc_info=True)
            return {"status": "error", "source": source, "error": str(e)}

    def list_user_sources(self, user_id: str) -> list[dict]:
        """按文件名聚合用户知识库，返回 [{source, chunks}]"""
        result = self._get_user_chunks(user_id)
        counts = Counter(m.get("source", "未知") for m in (result.get("metadatas") or []) if m)
        return [{"source": s, "chunks": c} for s, c in sorted(counts.items())]

    def delete_user_source(self, user_id: str, source: str) -> int:
        result = self._get_user_chunks(user_id, {"source": source})
        ids = result.get("ids") or []
        if ids:
            self.vector_store.delete(ids=ids)
            logger.info(f"用户 {user_id} 的知识库文件 {source} 已删除，共 {len(ids)} 个切片")
        return len(ids)

    def clear_user_documents(self, user_id: str) -> int:
        result = self._get_user_chunks(user_id)
        ids = result.get("ids") or []
        if ids:
            self.vector_store.delete(ids=ids)
            logger.info(f"用户 {user_id} 的知识库已清空，共 {len(ids)} 个切片")
        return len(ids)
