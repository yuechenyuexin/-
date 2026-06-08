import time
from collections import OrderedDict
from typing import Dict, Optional

from langchain_openai import OpenAIEmbeddings

from app.core.config import (
    API_KEY,
    BASE_URL,
    CACHE_ENABLED,
    CACHE_MAX_SIZE,
    CACHE_THRESHOLD,
    CACHE_TTL,
    EMBEDDING_MODEL,
)
from app.utils.logger import log_info


class MemoryCache:
    """纯内存语义缓存（按 session 隔离 + 精确匹配 + 语义相似度 + TTL + LRU）"""

    def __init__(self):
        self.cache: OrderedDict[str, Dict] = OrderedDict()
        self.embeddings = OpenAIEmbeddings(
            api_key=API_KEY,
            base_url=BASE_URL,
            model=EMBEDDING_MODEL,
            chunk_size=10,
            check_embedding_ctx_length=False,
        )

    @staticmethod
    def _cache_key(session_id: str, query: str) -> str:
        return f"{session_id}:{query.strip()}"

    def _get_embedding(self, text: str) -> list[float]:
        return self.embeddings.embed_query(text.strip())

    def _cosine_similarity(self, emb1: list[float], emb2: list[float]) -> float:
        dot = sum(a * b for a, b in zip(emb1, emb2))
        norm1 = sum(a * a for a in emb1) ** 0.5
        norm2 = sum(b * b for b in emb2) ** 0.5
        return dot / (norm1 * norm2 + 1e-8)

    def get(self, session_id: str, query: str) -> Optional[Dict]:
        if not CACHE_ENABLED or not self.cache:
            return None

        query = query.strip()
        cache_key = self._cache_key(session_id, query)
        session_prefix = f"{session_id}:"
        current_time = time.time()

        # 1. 精确匹配（同 session）
        if cache_key in self.cache:
            data = self.cache[cache_key]
            if current_time - data["timestamp"] < CACHE_TTL:
                self.cache.move_to_end(cache_key)
                data["timestamp"] = current_time
                return data["result"]
            self.cache.pop(cache_key)

        # 2. 语义相似度匹配（仅在同 session 内）
        query_emb = self._get_embedding(query)
        for cached_key, data in list(self.cache.items()):
            if not cached_key.startswith(session_prefix):
                continue
            if current_time - data["timestamp"] > CACHE_TTL:
                self.cache.pop(cached_key)
                continue

            cached_emb = data.get("query_embedding")
            if cached_emb:
                sim = self._cosine_similarity(query_emb, cached_emb)
                if sim >= CACHE_THRESHOLD:
                    self.cache.move_to_end(cached_key)
                    data["timestamp"] = current_time
                    return data["result"]
        return None

    def set(self, session_id: str, query: str, result: Dict):
        if not CACHE_ENABLED:
            return
        cache_key = self._cache_key(session_id, query.strip())
        query_emb = self._get_embedding(query.strip())
        self.cache[cache_key] = {
            "result": result,
            "query_embedding": query_emb,
            "timestamp": time.time(),
        }
        if len(self.cache) > CACHE_MAX_SIZE:
            self.cache.popitem(last=False)

    def clear_session(self, session_id: str) -> int:
        """清除指定 session 的全部缓存条目"""
        prefix = f"{session_id}:"
        keys = [key for key in self.cache if key.startswith(prefix)]
        for key in keys:
            self.cache.pop(key, None)
        return len(keys)


if CACHE_ENABLED:
    semantic_cache = MemoryCache()
    log_info("纯内存语义缓存已启用（按 session 隔离）")
else:
    semantic_cache = None
    log_info("缓存功能已关闭")
