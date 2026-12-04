import logging
from typing import Literal,Dict,Any
from app.core.state import GraphState
from app.services.evaluators import get_hallucination_grader, get_answer_grader
from app.services.llm import get_lite_llm
from langchain_core.messages import AIMessage
from app.core.prompts import RAW_SYSTEM_PERSONA
logger = logging.getLogger(__name__)


async def intent_node(state: GraphState) -> Dict[str, Any]:
    """
    🌟[重构为标准 Node]：执行 I/O 操作进行意图识别
    """
    logger.info("---🧠 NODE: INTENT CLASSIFICATION---")
    question = state["question"]
    lite_llm = get_lite_llm()

    prompt = f"""作为系统分发网关，分析以下查询应该走哪个数据源。
    仅允许输出以下三个词之一：
    - "local": 涉及私有业务、本地系统代码、个人简历情况、以及【所有闲聊、日常问答、职业建议、常识理论问题】。
    - "web": 仅涉及【强时效性】（如新闻/天气/当前时间/最新版本号）或【必须依靠外部精准数据支撑】的问题。
    - "both": 必须同时结合私有业务与外部最新文档时才使用。

    用户问题: {question}
    请绝对不要输出任何标点符号、换行或解释。"""

    response = await lite_llm.ainvoke(prompt)
    raw_content = response.content

    if isinstance(raw_content, list):
        text_content = "".join(
            [block.get("text", "") if isinstance(block, dict) else str(block) for block in raw_content])
    else:
        text_content = str(raw_content)

    intent = text_content.strip().lower()

    # 严格校验与容错
    if intent not in ["local", "web", "both"]:
        intent = "both"

    logger.info(f"---🎯 意图识别结果: [{intent.upper()}]---")
    return {"search_source": intent}


def pure_intent_router(state: GraphState) -> str:
    """🌟 纯计算路由边：满足 '禁止在条件边做I/O' 的契约"""
    source = state.get("search_source", "both")
    mapping = {"local": "retrieve", "web": "web_search", "both": "hybrid_search"}
    return mapping.get(source, "hybrid_search")


async def check_hallucination_and_relevance(
        state: GraphState
) -> Literal["max_retries_reached", "hallucination", "irrelevant", "useful"]:
    """Self-RAG 质检路由"""
    retry_count = state.get("retry_count", 0)
    search_source = state.get("search_source", "local")

    # 1. 重试次数熔断
    if retry_count >= 3:
        return "max_retries_reached"

    question = state.get("question", "")
    documents = state.get("documents",[])
    generation = state.get("generation", "")
    system_prompt = state.get("system_prompt", "")

    # 🌟 如果没查到资料，直接判定有用，跳过幻觉检测
    if not documents:
        logger.warning("召回文档为空，跳过幻觉检测，直接进入下一环节。")
        return "useful"

    docs_text = "\n\n".join([doc.page_content for doc in documents])
    full_system_context = system_prompt.strip() if system_prompt and system_prompt.strip() else RAW_SYSTEM_PERSONA.strip()

    # 2. 幻觉检测
    hallucination_grader = get_hallucination_grader()
    score_h_raw = await hallucination_grader.ainvoke({
        "documents": docs_text,
        "question": question,
        "system_prompt": full_system_context,
        "generation": generation
    })

    score_h = score_h_raw.content if hasattr(score_h_raw, "content") else str(score_h_raw)

    if "yes" not in score_h.strip().lower():
        if search_source in["web", "hybrid"]:
            logger.warning("---⚠️ 外部搜索引发幻觉，强制阻断重试---")
            return "max_retries_reached"
        return "hallucination"

    # 3. 相关性检测
    answer_grader = get_answer_grader()
    score_r_raw = await answer_grader.ainvoke({
        "question": question,
        "generation": generation
    })

    score_r = score_r_raw.content if hasattr(score_r_raw, "content") else str(score_r_raw)

    if "yes" not in score_r.strip().lower():
        if search_source in ["web", "hybrid"]:
            return "max_retries_reached"
        return "irrelevant"

    return "useful"
