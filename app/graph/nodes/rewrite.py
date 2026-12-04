import logging
from typing import Dict, Any
from app.core.state import GraphState
from app.services.evaluators import get_question_rewriter
from langchain_core.messages import RemoveMessage

logger = logging.getLogger(__name__)


async def rewrite_node(state: GraphState) -> Dict[str, Any]:
    """
    Self-RAG 重写问题节点，并清理上一轮被判定为幻觉的脏记忆
    """
    question = state["question"]
    current_retry = state.get("retry_count", 0)
    messages = state.get("messages",[])

    question_rewriter = get_question_rewriter()
    better_question = await question_rewriter.ainvoke({"question": question})

    updates = {
        "question": better_question,
        "retry_count": current_retry + 1
    }

    # 🌟 核心修复：把上一轮刚生成的、但被 Evaluator 否决的回答，从上下文中物理抹除！
    # 防止重试时 AI 看到自己刚才写错的内容导致逻辑错乱。
    if messages and messages[-1].type == "ai":
        if messages[-1].id:
            updates["messages"] =[RemoveMessage(id=messages[-1].id)]

    return updates