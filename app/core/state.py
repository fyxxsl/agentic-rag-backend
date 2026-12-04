from typing import TypedDict, Optional, Dict, Any,List,Annotated,Literal
from langgraph.graph.message import add_messages
from langchain_core.documents import Document
from pydantic import BaseModel, Field


class GraphState(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    question: str
    system_prompt: Optional[str]
    documents: List[Document]
    generation: str

    # 🌟 新增：由意图识别节点写入的来源
    search_source: Literal["local", "web", "both"]

    retry_count: int
    # 删除了 web_fallback 字段

class KnowledgePoint(BaseModel):
    category: Literal["medical", "finance", "general_tech", "other"] = Field(description="知识领域分类")
    is_time_sensitive: bool = Field(description="是否对时间敏感(如医疗方案、最新金融政策)")
    core_concept: str = Field(description="知识点核心摘要（用于向量化搜索的主键）")
    detailed_content: str = Field(description="具体知识内容（QA整合或事实陈述）")

class ExtractedKnowledge(BaseModel):
    points: List[KnowledgePoint]

class RpaState(TypedDict):
    task: str
    dom_context: Optional[str]
    ocr_boxes: Optional[List[Dict[str, Any]]]  # L2 数据: [{"text": "登录", "box":[x1, y1, x2, y2]}]
    image_base64: Optional[str]  # L3 数据: 网页截图

    current_level: str  # 记录当前执行的层级 (L1/L3)
    decision: Optional[Dict[str, Any]]
    error: Optional[str]