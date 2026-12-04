import logging
from typing import Any, Dict
from app.core.state import GraphState
from app.services.evaluators import get_retrieval_grader

logger = logging.getLogger(__name__)


async def grade_documents(state: GraphState) -> Dict[str, Any]:
    logger.info("---⚖️ NODE: GRADE DOCUMENTS---")

    question = state.get("question", "")
    documents = state.get("documents", [])

    search_source = state.get("search_source", "local")

    # 🌟 极速优化：如果是本地知识库查出来的，直接全盘信任放行，省下 2.5 秒的 LLM 判定耗时！
    if search_source == "local":
        logger.info("---GRADE: 来源为本地私有库，信任向量分数，直接放行---")
        return {"documents": documents}

    retrieval_grader = get_retrieval_grader()

    # 1. 移除了图片特征拼接逻辑，直接使用纯文本 question 匹配
    batch_inputs = [
        {
            "question": question,
            "document": d.page_content
        }
        for d in documents
    ]

    logger.info(f"---GRADE: 正在并发评估 {len(documents)} 篇文档...---")
    try:
        scores = await retrieval_grader.abatch(
            batch_inputs,
            config={"max_concurrency": 5}
        )
    except Exception as e:
        logger.error(f"---GRADE ERROR: 并发评分失败: {e}---")
        # 容错降级：直接放行
        return {"documents": documents, "web_fallback": False}

    filtered_docs = []

    for d, score in zip(documents, scores):
        # 2. 增强解析鲁棒性：兼容 score 为 AIMessage 或纯 str 的情况
        score_text = score.content if hasattr(score, "content") else str(score)
        grade = score_text.lower()

        # 3. 优化日志输出：加入上游检索节点附加的 score (向量相似度)，便于联合调试
        qdrant_score = d.metadata.get("score", 0.0)

        if "yes" in grade:
            logger.info(f"  [√] 保留 (Qdrant Score: {qdrant_score:.4f})")
            filtered_docs.append(d)
        else:
            logger.debug(f"  [X] 剔除 (Qdrant Score: {qdrant_score:.4f})")

    web_fallback = False
    # if web_fallback:
    #     logger.warning("---GRADE: 知识库内容全部判定无关，触发 WEB FALLBACK---")
    # else:
    #     logger.info(f"---GRADE: 过滤完成，保留了 {len(filtered_docs)} 篇强相关文档---")

    # 返回覆盖 state 的 documents
    return {"documents": filtered_docs, "web_fallback": web_fallback}

