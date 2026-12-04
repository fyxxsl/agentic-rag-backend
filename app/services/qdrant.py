import os
import logging
from functools import lru_cache
from qdrant_client import QdrantClient, AsyncQdrantClient
from qdrant_client.http import models

# 引入 LangChain 的 Qdrant 集成库
from langchain_qdrant import QdrantVectorStore

# 【契约】预留对 llm.py 的依赖，用于获取 BGE-M3 向量化模型
from app.services.llm import get_embeddings

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_async_qdrant_client() -> AsyncQdrantClient:
    """
    获取异步 Qdrant 客户端 (启用 gRPC 加速与防抖超时配置)
    """
    api_key = os.environ.get("QDRANT_API_KEY",None)  # 优化 2: os.environ.get 比 os.getenv 性能略优
    DEFAULT_QDRANT_URL = os.getenv("QDRANT_URL")

    logger.info(f"[Async] Connecting to Qdrant at: {DEFAULT_QDRANT_URL}")

    return AsyncQdrantClient(
        url=DEFAULT_QDRANT_URL,
        api_key=api_key,
        timeout=15.0,  # 优化 3: 强制设定 15 秒 I/O 超时，防止向量库负载过高时卡死应用层
        prefer_grpc=True  # 优化 4: 优先走 gRPC 信道（如果服务器开启了 6334 端口），大幅降低序列化开销
    )


