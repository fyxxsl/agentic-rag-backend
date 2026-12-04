import logging
from langgraph.graph import StateGraph, START, END
from app.core.state import RpaState
from app.services.llm import get_rpa_llm
from langchain_core.messages import HumanMessage

logger = logging.getLogger(__name__)
# ================= 节点定义 =================

def l1_dom_node(state: RpaState) -> RpaState:
    """L1: 纯文本 DOM 结构分析 (2.5-Flash)"""
    llm = get_rpa_llm("L1")
    prompt = f"""
    目标任务: {state['task']}
    当前页面 DOM 结构:
    {state.get('dom_context', '')}

    请在 DOM 中寻找目标。若找不到、存在动态渲染或 Canvas 屏蔽，请将 action 设置为 'fallback_vision'。
    """
    response = llm.invoke(prompt)
    return {"decision": response.model_dump(), "current_level": "L1"}


def l3_vision_node(state: RpaState) -> RpaState:
    """L3: 基于 SoM 红框字典的视觉降维分析 (3.1-Flash-Lite 或 2.5-Flash)"""
    llm = get_rpa_llm("L3")

    # ==========================================
    # 变更点 1: 彻底移除 OCR 逻辑，拥抱 SoM 字典
    # 注意: 前端传来的 state['task'] 此时已经包含了你之前写的那个
    # 带有 `main_task` 和 `som_map_str` 的通用 Prompt 模板。
    # ==========================================
    content = [
        {"type": "text", "text": f"{state['task']}\n"},
        {"type": "text",
         "text": "注意：绝对禁止大模型自行盲猜物理坐标！必须且只能从提供的字典中，根据红色数字编号查找对应的 [X, Y] 坐标。"}
    ]

    # 变更点 2: 强制断言 MIME 类型为 JPEG (因为 Win11 端已经换用 jpeg 压缩)
    if state.get("image_base64"):
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{state['image_base64']}"}
        })

    msg = HumanMessage(content=content)

    # 变更点 3: 加入 try-except 容错机制，捕获 Lite 预览版可能出现的 JSON 格式异常
    try:
        response = llm.invoke([msg])
        decision_data = response.model_dump()
    except Exception as e:
        # 触发兜底机制，回退至稳定的 GA 版本
        logger.debug(f"L3 Preview 模型解析 Schema 失败，触发 Fallback。错误: {e}")
        fallback_llm = get_rpa_llm("L3", is_fallback=True)
        response = fallback_llm.invoke([msg])
        decision_data = response.model_dump()

    return {"decision": decision_data, "current_level": "L3"}


# ================= 路由逻辑 =================

def perception_router(state: RpaState) -> str:
    """
    根据 Win11 传来的数据决定进入哪个分析层级。
    如果在 Win11 端 DOM 解析失败并截取了图像，这里将直接路由进 L3。
    """
    if state.get("image_base64"):
        return "l3_vision"
    return "l1_dom"


# ================= 图结构组装 =================

rpa_workflow = StateGraph(RpaState)

rpa_workflow.add_node("l1_dom", l1_dom_node)
rpa_workflow.add_node("l3_vision", l3_vision_node)

rpa_workflow.add_conditional_edges(
    START,
    perception_router,
    {
        "l1_dom": "l1_dom",
        "l3_vision": "l3_vision"
    }
)

rpa_workflow.add_edge("l1_dom", END)
rpa_workflow.add_edge("l3_vision", END)

# rpa_app = rpa_workflow.compile()