import os
import logging
from typing import Optional
from functools import lru_cache
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


google_api_key = os.getenv("GOOGLE_API_KEY")
pro_model = os.getenv("PRO_MODEL")
fast_model = os.getenv("FAST_MODEL")
image_model = os.getenv("IMAGE_MODEL_NAME")
lite_model = os.getenv("LITE_MODEL")

@lru_cache(maxsize=4)
def _get_gemini_instance(
        model_name: str,
        temperature: float = 0.0,
        max_retries: int = 3,
        streaming: bool = False  # 默认关闭，仅给 PRO 开启
) -> ChatGoogleGenerativeAI:
    """
    【内部通用工厂】
    变更点: 剥离环境变量依赖，使其成为纯函数，完美适配 lru_cache
    """
    return ChatGoogleGenerativeAI(
        model=model_name,
        temperature=temperature,
        max_retries=max_retries,
        api_key=google_api_key, # 依赖注入
        streaming=streaming
    )

# ====================================================================
# 细粒度模型调度池 (The Multi-Agent Model Pool)
# ====================================================================

def get_final_llm() -> ChatGoogleGenerativeAI:
    """[重活/慢思考] 最终 RAG 推理引擎"""
    return _get_gemini_instance(
        model_name=pro_model,
        temperature=0.2,
        streaming=True  # 仅此处开启流式，对接 FastAPI 的 astream_events
    )

def get_flash_llm() -> ChatGoogleGenerativeAI:
    """[打分/评估] 用于 Evaluators 的高并发逻辑判断"""
    return _get_gemini_instance(
        model_name=fast_model,
        temperature=0.0,
        streaming=False # 评估器必须关闭流式，保障 .abatch() 和 JSON Schema 输出
    )

def get_image_llm() -> ChatGoogleGenerativeAI:
    """[视觉解析] 专用于 main.py 前置拦截提取图像 Context"""
    return _get_gemini_instance(
        model_name=image_model,
        temperature=0.0,
        streaming=False
    )

def get_lite_llm() -> ChatGoogleGenerativeAI:
    """[极速轻量] 备用池：用于极低延迟的路由、意图识别"""
    return _get_gemini_instance(
        model_name=lite_model,
        temperature=0.0,
        streaming=False
    )


# ====================================================================
# 向量模型 (Embedding)
# ====================================================================

@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    """
    BGE-M3 向量模型 (严格单例)
    注意：强烈建议在 FastAPI 的 lifespan/startup 事件中主动调用一次此函数，完成模型预热。
    """
    import torch
    # 动态检测，无需外部传参
    device = "cuda" if torch.cuda.is_available() else "cpu"

    logger.info(f"Loading BGE-M3 model on device: {device} (Singleton Initialization)")

    return HuggingFaceEmbeddings(
        model_name="BAAI/bge-m3",
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True}
    )


class RpaActionSchema(BaseModel):
    action: str = Field(
        description="click, fill, scroll, wait, finish, fallback_vision (当DOM找不到目标时必须返回此项)")
    target: str = Field(description="CSS 选择器, 或 OCR 坐标 [x, y], 若 fallback_vision 则留空")
    value: Optional[str] = Field(default=None, description="填入的文本")
    reasoning: str = Field(description="做出此决策的简短理由")


def get_rpa_llm(task_level: str = "L1", is_fallback: bool = False) -> ChatGoogleGenerativeAI:
    model_mapping = {
        "L1": "gemini-4-hydrogen",
        "L3": "gemini-4-hydrogen",
        "Fallback": "gemini-4-hydrogen",
    }

    target_model = model_mapping["Fallback"] if is_fallback else model_mapping.get(task_level, "gemini-4-hydrogen")

    llm = ChatGoogleGenerativeAI(
        model=target_model,
        temperature=0.0,  # 确保幻觉率最低
        api_key=os.getenv("GOOGLE_API_KEY"),
        max_retries=1  # 将重试交给外层代码控制，避免此处死锁
    )
    return llm.with_structured_output(RpaActionSchema)
