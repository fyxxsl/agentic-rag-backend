import os
import uuid
import asyncio
import logging
from typing import Any, Dict,List,Union
from langchain_core.documents import Document
from tavily import AsyncTavilyClient
from app.core.state import GraphState,ExtractedKnowledge
from app.services.llm import get_lite_llm
from app.services.llm import get_flash_llm
from app.services.llm import get_embeddings
from app.services.qdrant import get_async_qdrant_client
from qdrant_client.models import PointStruct
logger = logging.getLogger(__name__)
api_key = os.getenv("TAVILY_API_KEY")

# =========================================================
# 第一层：纯净的底层 I/O 函数 (与 GraphState 完全解耦)
# =========================================================

async_tavily_client = AsyncTavilyClient(api_key=api_key)

async def _execute_search(query: str, max_results: int = 3) -> List[Dict[str, Any]]:
    """原生异步搜索执行器"""
    try:
        response = await async_tavily_client.search(
            query=query,
            search_depth="advanced",
            max_results=max_results,
            include_answer=False,
            include_raw_content=False
        )
        return response.get("results",[])
    except Exception as e:
        # logger.error(f"🌐 Tavily Error for query '{query}': {str(e)}")
        return []

async def _fetch_web_docs(question: str) -> List[Document]:
    """底层：执行网络搜索逻辑（强制使用原语言，移除耗时的 LLM 翻译兜底）"""
    # 直接使用原问题搜索，查不到就坦然接受查不到的结果
    search_results = await _execute_search(question)

    return[
        Document(
            page_content=item.get("content", ""),
            metadata={"source": item.get("url", "web_search"), "title": item.get("title", ""), "type": "web"}
        )
        for item in search_results
    ]


async def _fetch_local_docs(question: str, limit: int = 8, score_threshold: float = 0.5) -> List[Document]:
    """底层：执行 Qdrant 向量检索"""
    embedder = get_embeddings()
    async_qdrant = get_async_qdrant_client()
    collection_name = os.environ.get("QDRANT_COLLECTION_NAME")

    query_vector = await embedder.aembed_query(question)
    response = await async_qdrant.query_points(
        collection_name=collection_name,
        query=query_vector,
        limit=limit,
        score_threshold=score_threshold
    )

    docs = []
    for point in response.points:
        if point.payload:
            # 修复：动态分离 page_content 与其他扁平化的 metadata 字段
            meta_dict = {k: v for k, v in point.payload.items() if k != "page_content"}
            meta_dict["score"] = point.score
            meta_dict["point_id"] = str(point.id)

            docs.append(
                Document(
                    page_content=point.payload.get("page_content", ""),
                    metadata=meta_dict
                )
            )
    return docs


# =========================================================
# 第二层：LangGraph 节点层 (仅负责组装数据与回写 State)
# =========================================================

def extract_pure_text(content: Union[str, list]) -> str:
    """
    统一降维解析 LangChain Message Content，提取纯文本。
    """
    if isinstance(content, list):
        return "".join([
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        ])
    return str(content)

async def web_search(state: GraphState) -> Dict[str, Any]:
    """Node: 纯外部搜索"""
    logger.info("---🌐 NODE: WEB SEARCH---")
    web_results = await _fetch_web_docs(state["question"])
    return {
        "documents": web_results,
        "search_source": "web"
    }


async def retrieve(state: GraphState) -> Dict[str, Any]:
    """Node: 纯本地检索"""
    logger.info("---🔍 NODE: RETRIEVE (知识库向量检索)---")
    local_results = await _fetch_local_docs(state["question"])
    return {
        "documents": local_results,
        "search_source": "local"  # 补充状态标记，确保严谨
    }


async def hybrid_search(state: GraphState) -> Dict[str, Any]:
    """Node: 并行混合检索"""
    logger.info("---⚡ NODE: HYBRID SEARCH (并发双搜)---")
    question = state["question"]

    # asyncio.gather 高并发执行双端底层 I/O
    local_task = _fetch_local_docs(question)
    web_task = _fetch_web_docs(question)

    local_docs, web_docs = await asyncio.gather(local_task, web_task)

    # 返回统一合并结果，重置重试计数，标记混合来源
    return {
        "documents": local_docs + web_docs,
        "search_source": "hybrid"
    }


async def insert_to_qdrant(
        content: str,
        metadata: Dict[str, Any],
        vector: List[float]
) -> str:
    """
    全新插入：生成全新 UUID 并写入 Qdrant
    """
    collection_name = os.getenv("QDRANT_COLLECTION_NAME")
    point_id = uuid.uuid4().hex
    async_qdrant = get_async_qdrant_client()
    # 统一将文本内容放入 page_content 字段，对齐 LangChain Document 结构
    payload = {"page_content": content, **metadata}

    await async_qdrant.upsert(
        collection_name=collection_name,
        points=[
            PointStruct(
                id=point_id,
                vector=vector,
                payload=payload
            )
        ]
    )
    logger.info(f"Inserted new memory [{point_id}] to {collection_name}")
    return point_id


async def update_qdrant_knowledge(
        point_id: str,
        new_content: str,
        metadata: Dict[str, Any],
        new_vector: List[float]
) -> None:
    """
    更新操作：强制要求同时传入新向量与新文本，以保证语义一致性
    Qdrant 的 upsert 在 ID 存在时即为全量覆盖更新
    """
    collection_name = os.getenv("QDRANT_COLLECTION_NAME")
    payload = {"page_content": new_content, **metadata}
    async_qdrant = get_async_qdrant_client()
    await async_qdrant.upsert(
        collection_name=collection_name,
        points=[
            PointStruct(
                id=point_id,
                vector=new_vector,
                payload=payload
            )
        ]
    )
    logger.info(f"Updated existing memory [{point_id}] in {collection_name}")

async def extract_and_persist_knowledge(messages: list):
    """
    旁路任务：将抛弃的短时记忆提取为长效结构化知识，并融合进 Qdrant
    """
    if not messages:
        return

    # 1. 重构旧对话为纯文本
    chat_history = "\n".join([f"{m.type}: {m.content}" for m in messages])

    # 2. 调用模型提取知识 (强制 JSON 模式)
    llm = get_flash_llm().with_structured_output(ExtractedKnowledge)
    prompt = f"分析以下对话历史，提取有价值的长期记忆和知识点：\n{chat_history}"

    try:
        extraction_result: ExtractedKnowledge = await llm.ainvoke(prompt)
    except Exception as e:
        logger.error(f"Knowledge Extraction Failed: {e}")
        return
    embedder = get_embeddings()
    # 3. 遍历知识点，执行去重与向量库 upsert
    for point in extraction_result.points:
        # 1. 生成当前新知识的特征向量
        vector = await embedder.aembed_query(point.core_concept)

        # 2. 去重检索：在 Qdrant 中搜索相似度 > 0.85 的现有知识
        existing_docs = await _fetch_local_docs(point.core_concept, limit=1, score_threshold=0.85)

        if existing_docs:
            # 3. 分支 A - 已存在：执行拼接逻辑，并重新生成 merged_vector 更新
            existing_doc = existing_docs[0]
            if point.is_time_sensitive:
                merged_content = f"{existing_doc.page_content}\n[Update]: {point.detailed_content}"
                merged_vector = await embedder.aembed_query(merged_content)

                await update_qdrant_knowledge(
                    point_id=existing_doc.metadata["point_id"],
                    new_content=merged_content,
                    metadata={"category": point.category, "concept": point.core_concept},
                    new_vector=merged_vector
                )
        else:
            # 4. 分支 B - 不存在：执行全新 Insert
            await insert_to_qdrant(
                content=point.detailed_content,
                metadata={"category": point.category, "concept": point.core_concept},
                vector=vector  # <==== 这里使用了刚生成的 vector！
            )
