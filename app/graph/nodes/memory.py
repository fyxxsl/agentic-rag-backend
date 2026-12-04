import asyncio
import logging
from typing import Dict, Any
from langchain_core.messages import RemoveMessage
from langchain_core.runnables import RunnableConfig
from app.core.state import GraphState
from app.graph.nodes.search import extract_and_persist_knowledge


logger = logging.getLogger(__name__)

_background_tasks = set()

async def memory_manager(state: GraphState, config: RunnableConfig) -> Dict[str, Any]:
    messages = state["messages"]
    KEEP_LAST_N = 4  # 保留最近 4 条 (2轮)

    updates = {
        "documents":[],
        "image_context": "",
    }

    # 修复：直接按 KEEP_LAST_N 截断，不再预留 index 0
    if len(messages) > KEEP_LAST_N:
        # 切片找出需要丢弃的旧消息 (排除末尾 KEEP_LAST_N 条)
        old_messages = messages[:-KEEP_LAST_N]

        # 修复：强引用异步任务防 GC，并绑定回调自动清理
        task = asyncio.create_task(extract_and_persist_knowledge(old_messages))
        _background_tasks.add(task)
        task.add_done_callback(_background_tasks.discard)

        updates["messages"] = [RemoveMessage(id=m.id) for m in old_messages if m.id]

    return updates


