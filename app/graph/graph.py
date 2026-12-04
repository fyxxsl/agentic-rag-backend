from langgraph.graph import StateGraph, START, END
from app.core.state import GraphState

# 导入节点
from app.graph.nodes.search import retrieve,web_search,hybrid_search
from app.graph.nodes.grade_documents import grade_documents
from app.graph.nodes.generate import generate
from app.graph.nodes.rewrite import rewrite_node
from app.graph.nodes.memory import memory_manager

# 导入已解耦的路由逻辑 (确保使用前一个文件优化后的路由函数)
from app.graph.routing import intent_node, pure_intent_router, check_hallucination_and_relevance

workflow = StateGraph(GraphState)

# 1. 注册节点
workflow.add_node("intent_classification", intent_node) # 🌟 注册新节点
workflow.add_node("retrieve", retrieve)
workflow.add_node("grade_documents", grade_documents)
workflow.add_node("web_search", web_search)
workflow.add_node("generate", generate)
workflow.add_node("rewrite_question", rewrite_node)
workflow.add_node("hybrid_search", hybrid_search)
workflow.add_node("memory_manager", memory_manager)

# 2. 编排边流转
# START 必须指向意图识别节点
workflow.add_edge(START, "intent_classification")

# 意图识别后，使用纯计算边进行分发
workflow.add_conditional_edges(
    "intent_classification",
    pure_intent_router,
    {
        "retrieve": "retrieve",
        "web_search": "web_search",
        "hybrid_search": "hybrid_search"
    }
)

# 检索节点汇聚到评估 (Web搜索由于自带高可信度，可直接生成)
workflow.add_edge("retrieve", "grade_documents")
workflow.add_edge("hybrid_search", "grade_documents")

# 🌟 修复：删除原有的 simple_grade_router，评估完直接生成！
workflow.add_edge("grade_documents", "generate")
workflow.add_edge("web_search", "generate")

# Self-RAG 闭环
workflow.add_conditional_edges(
    "generate",
    check_hallucination_and_relevance,
    {
        "useful": "memory_manager",  # 成功，进入记忆封存
        "hallucination": "rewrite_question",
        "irrelevant": "rewrite_question",
        "max_retries_reached": "memory_manager" # 熔断，带着瑕疵去封存并结束
    }
)

# 🌟 修复：重写问题后，必须回到 intent_classification 重新分发数据源！
workflow.add_edge("rewrite_question", "intent_classification")

# 收口
workflow.add_edge("memory_manager", END)

# 8. 编译图 (FastAPI lifespan 预热层通过调用 app = compile() 获取该单例)
# app = workflow.compile()