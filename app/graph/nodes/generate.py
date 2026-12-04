import logging
from typing import Any, Dict
from langchain_core.runnables import RunnableConfig
from langchain_core.output_parsers import StrOutputParser
# 移除 ChatPromptTemplate，引入原生消息体
from langchain_core.messages import SystemMessage, HumanMessage
from app.core.prompts import RAW_SYSTEM_PERSONA
from app.core.state import GraphState
from app.services.llm import get_final_llm
from langchain_core.messages import AIMessage

logger = logging.getLogger(__name__)

def format_docs(docs) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


async def generate(state: GraphState, config: RunnableConfig) -> Dict[str, Any]:
    logger.info("---🧠 NODE: GENERATE---")

    # question = state["question"] # 这里不需要单独拿 question 构建 HumanMessage 了
    documents = state.get("documents", [])
    system_prompt = state.get("system_prompt", "")

    # 获取图中流转的历史消息（包含了第一步注入图片旁白的 HumanMessage）
    state_messages = state.get("messages", [])
    current_retry_count = state.get("retry_count", 0)

    # 1. 动态组装 System Prompt
    if system_prompt and system_prompt.strip():
        system_context = system_prompt.strip()
    else:
        system_context = RAW_SYSTEM_PERSONA.strip()

    # 拼装 RAG 上下文
    rag_context = format_docs(documents) if documents else "未检索到相关的参考资料。"
    system_context += (
        f"\n\n=== 📚 知识库检索上下文 (Context) ===\n"
        f"{rag_context}\n"
        f"===================================\n"
        f"请基于上述上下文进行客观分析与回答。"
    )

    # 2 & 3. 构建原生 Message 列表
    # 将组装好的系统提示设为首位，后接所有的上下文 messages
    messages = [SystemMessage(content=system_context)] + state_messages

    # 4. 获取终局生成 LLM 实例 (PRO_MODEL)
    llm = get_final_llm().with_config(tags=["stream_ui"])

    # 5. 组装 Chain 并异步执行
    rag_chain = llm | StrOutputParser()
    response = await rag_chain.ainvoke(messages, config=config)

    logger.info("---GENERATE COMPLETE---")

    return {
        "generation": response,
        "messages": [AIMessage(content=response)],
        # 🌟 移除 retry_count，不要在这里无故递增。
        # 交给 rewrite.py 在真实触发重试时去 +1。
    }

