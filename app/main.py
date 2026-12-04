from dotenv import load_dotenv
# 1. 第一步：必须最先执行，把 .env 注入进系统的环境变量中
load_dotenv()

import os
import time
import uuid
import logging
import asyncio
from contextlib import asynccontextmanager
from typing import AsyncGenerator, Optional, List, Any
from langchain_core.messages import HumanMessage
import json
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, ConfigDict
from langchain_core.runnables import RunnableConfig
from app.services.llm import get_image_llm
from fastapi import FastAPI, Depends, HTTPException, Security,Header
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from redis.asyncio import Redis as AsyncRedis
from langgraph.checkpoint.redis.aio import AsyncRedisSaver
from app.services.llm import get_embeddings
from app.services.qdrant import get_async_qdrant_client

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 全局变量持有你的 LangGraph 引擎
rag_engine = None
rpa_engine = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global rag_engine, rpa_engine
    logger.info("⏳[Lifespan] 开始预加载 LangGraph 引擎及向量库资源...")

    try:
        # 为了防止循环导入，放在函数内部局部导入是可行的
        from app.graph.graph import workflow as rag_workflow
        from app.graph.rpa_graph import rpa_workflow
        redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
        get_embeddings()
        get_async_qdrant_client()

        # 核心修复点 1：开启 Redis 连接上下文
        async with AsyncRedisSaver.from_conn_string(redis_url) as checkpointer:

            # 初始化 Redis 中的搜索索引 (非常重要)
            await checkpointer.asetup()

            # 编译图，注入记忆
            rag_engine = rag_workflow.compile(checkpointer=checkpointer)

            # 【注意】你的 rpa_engine 没加 checkpointer。
            # 如果你的 RPA 是单次执行/无状态的，这样写是正确的；
            # 如果它也需要对话记忆，请也填上 checkpointer=checkpointer
            rpa_engine = rpa_workflow.compile()

            logger.info("✅ [Lifespan] LangGraph 引擎预加载完成，服务就绪！")

            # 核心修复点 2：将 yield 放在 async with 内部！
            # 这样 FastAPI 服务运行期间，Redis 连接会一直保持。
            # 当接收到关机信号(Ctrl+C)，代码才会继续往下执行，退出 async with 块并自动安全断开 Redis。
            yield

    except Exception as e:
        logger.error(f"❌[Lifespan] 引擎预加载失败: {str(e)}")
        raise e

    finally:
        # 核心修复点 3：使用 finally 确保即使服务崩溃退出也能清理全局变量
        logger.info("🛑[Lifespan] 服务正在关闭，执行资源清理...")
        rag_engine = None
        rpa_engine = None
        get_embeddings.cache_clear()
        get_async_qdrant_client.cache_clear()

# =====================================================================
# 2. 基础 FastAPI 应用初始化
# =====================================================================
# 【修改点2】将 lifespan 绑定到 FastAPI 实例
app = FastAPI(
    title="Advanced RAG Engine API",
    description="基于 LangGraph 构建的 CRAG + Self-RAG 闭环引擎 HTTP 服务层",
    version="1.0.0",
    lifespan=lifespan
)

security = HTTPBearer()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class OpenAIMessage(BaseModel):
    role: str
    content: Any  # 🌟 关键修改：改为 Any。防止 Chatbox 发送复杂结构（如图片数组）导致字符串校验报错

    # 允许接收任何未知的额外字段
    model_config = ConfigDict(extra="allow")


class OpenAIChatRequest(BaseModel):
    model: Any = "advanced-rag"
    messages: List[OpenAIMessage]
    stream: Optional[bool] = False

    # 允许接收任何未知的额外字段 (temperature, top_p, presence_penalty 等通通放行)
    model_config = ConfigDict(extra="allow")


# =====================================================================
# 5. RESTful API 路由定义
# =====================================================================


async def fast_system_bypass(request: OpenAIChatRequest, title: str = "工作流会话"):
    """拦截前端自动生成标题的请求，直接秒回，节省算力并防止污染 RAG 记忆"""

    # 🌟 修复：在整个请求生命周期内共享同一个 ID 和时间戳
    req_id = f"chatcmpl-{uuid.uuid4().hex}"
    created_time = int(time.time())
    model_name = request.model if request.model else "system-bypass"

    if not request.stream:
        return JSONResponse(content={
            "id": req_id,
            "object": "chat.completion",
            "created": created_time,
            "model": model_name,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": title},
                "finish_reason": "stop"
            }]
        })
    else:
        async def fast_stream():
            # 1. 初始块：通知前端开始，定义 role
            start_chunk = {
                "id": req_id, "object": "chat.completion.chunk", "created": created_time, "model": model_name,
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]
            }
            yield f"data: {json.dumps(start_chunk, ensure_ascii=False)}\n\n"

            # 2. 内容块：发送真实标题内容
            content_chunk = {
                "id": req_id, "object": "chat.completion.chunk", "created": created_time, "model": model_name,
                "choices": [{"index": 0, "delta": {"content": title}, "finish_reason": None}]
            }
            yield f"data: {json.dumps(content_chunk, ensure_ascii=False)}\n\n"

            # 3. 结束块：发送 stop 标识
            end_chunk = {
                "id": req_id, "object": "chat.completion.chunk", "created": created_time, "model": model_name,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]
            }
            yield f"data: {json.dumps(end_chunk, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(fast_stream(), media_type="text/event-stream")


# =========================================================
# 2. 新增：独立的 OCR 文字提取工具函数
# =========================================================
async def extract_text_from_images(image_urls: List[str]) -> str:
    """
    使用轻量多模态模型（如 Gemini Flash）对图片进行全面解析。
    不局限于 OCR，而是提取文字、解析图表、描述场景，转化为高密度的 RAG 上下文。
    """
    try:
        llm = get_image_llm()

        # 🌟 优化后的全维视觉解析 Prompt
        system_instruction = (
            "你是一个专业的多模态视觉解析引擎。请仔细观察提供的所有图片，并按以下结构输出：\n\n"
            "【全局摘要】（务必放在最开头！用50字以内的一句话，精炼概括所有图片的核心主题、共同点或整体意图。）\n\n"
            "然后，请提供详细解析：\n"
            "1. 【文本内容】如果包含大段文字/文档，请完整提取并保留原有结构。\n"
            "2. 【图表数据】如果是数据图表，请总结其核心主题、关键数据节点和明显趋势。\n"
            "3. 【逻辑架构】如果是流程图/架构图，请清晰描述其节点关系与流转逻辑。\n"
            "4. 【场景画面】如果是照片截图，请详细描述核心主体、外观细节及环境。\n"
            "请客观精准输出，不要包含寒暄语。"
        )

        content = [{"type": "text", "text": system_instruction}]

        # 🌟 修复潜在的 URL 拼接 Bug
        for img_url in image_urls:
            # 去除可能携带的首尾空格
            img_url = img_url.strip()

            if img_url.startswith("http://") or img_url.startswith("https://"):
                # 如果是网络链接，直接使用
                url_to_use = img_url
            elif img_url.startswith("data:image"):
                # 如果已经是标准 base64 data URI，直接使用
                url_to_use = img_url
            else:
                # 兜底：假设传入的是没有头部声明的裸 base64 字符串
                url_to_use = f"data:image/jpeg;base64,{img_url}"

            content.append({"type": "image_url", "image_url": {"url": url_to_use}})

        # 发起异步调用
        response = await llm.ainvoke([HumanMessage(content=content)])

        return str(response.content).strip()

    except Exception as e:
        logger.error(f"图片上下文提取失败: {str(e)}")
        # 为了不中断整个聊天流程，失败时返回友好的占位符
        return f"[系统提示：后台尝试解析用户上传的图片失败，错误信息: {str(e)}。请告知用户图片未成功读取。]"

def get_current_user_id(credentials: HTTPAuthorizationCredentials = Security(security)) -> str:
    token = credentials.credentials
    if not token:
        raise HTTPException(status_code=401, detail="Missing API Key")
    # 此处的 token 即为用户在 Chatbox 中填写的 API Key
    return token

@app.get("/v1/models")
async def list_models(user_id: str = Depends(get_current_user_id)):
    return {
        "object": "list",
        "data":[
            {
                "id": "gemini-4-hydrogen", # 改为你实际使用的模型名
                "object": "model",
                "created": int(time.time()),
                "owned_by": "custom"
            }
        ]
    }

# 优化 1: 将状态映射表提至外部，避免事件循环内重复初始化
RAG_STATUS_MAP = {
    "retrieve": "> 🔍 **引擎状态**: 正在检索相关知识库记录...\n\n",
    "grade_documents": "> ⚖️ **引擎状态**: 正在过滤无关历史文档...\n\n",
    "web_search": "> 🌐 **引擎状态**: 触发兜底机制，执行全网搜索...\n\n",
    "rewrite_question": "> 🔄 **引擎状态**: 检索失败，重写特征重试...\n\n"
}

# =========================================================
# 3. 彻底重构 /v1/chat/completions 路由逻辑
# =========================================================
@app.post("/v1/chat/completions")
async def openai_chat_completions(
        request: OpenAIChatRequest,
        user_id: str = Depends(get_current_user_id),
        x_conversation_id: Optional[str] = Header(None, alias="X-Conversation-Id")
):
    if not x_conversation_id:
        x_conversation_id = "default_conversation"
    if not request.messages:
        return JSONResponse(status_code=400, content={"error": "messages empty"})

    # 1. 遍历消息，优雅分离 System 和 User
    system_prompt_list = [str(msg.content) for msg in request.messages if msg.role == "system"]
    system_prompt = "\n".join(system_prompt_list)

    # 找到最后一条 user 消息
    last_user_msg = next((msg for msg in reversed(request.messages) if msg.role == "user"), request.messages[-1])
    last_user_content = last_user_msg.content

    # 2. 解析用户的多模态内容
    text_parts = []
    image_parts = []

    if isinstance(last_user_content, list):
        for item in last_user_content:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    text_parts.append(str(item.get("text", "")))
                elif item.get("type") == "image_url":
                    url_data = item.get("image_url", {}).get("url", "")
                    if url_data:
                        image_parts.append(url_data)
        user_text = " ".join(text_parts).strip()
    else:
        user_text = str(last_user_content).strip()

    # 拦截聊天工具自动起标题的后台请求
    bypass_keywords = [
        # 原有关键词
        "give this conversation a name", "name this conversation", "generate a short title",
        "summarize a short title", "title for this conversation", "简短的标题", "起一个标题",
        "为本次对话", "总结标题",

        # 🌟 新增高频拦截词 (覆盖各大主流客户端的隐含 Prompt)
        "write a title", "conversation title", "title:", "为以下对话", "提取标题",
        "生成标题", "short title", "generate a title", "summarize the conversation in",
        "summarize the following conversation", "用一句话总结", "起个标题"
    ]

    # 只要命中以上任何一个常见起标题 prompt，立刻拦截秒回
    if any(keyword in user_text.lower() for keyword in bypass_keywords):
        # 你甚至可以加上一点时间特征，让每次生成的标题稍微有点不一样
        # title_str = f"RAG会话 {time.strftime('%H:%M')}"
        return await fast_system_bypass(request, title="工作流引擎会话")

    # 3. 如果包含图片，立即异步提取文字
    extracted_image_text = ""
    if image_parts:
        extracted_image_text = await extract_text_from_images(image_parts)

    # 4. 构建用于 RAG 检索的纯净 Question (不被图片长文本污染)
    if extracted_image_text:
        # 提取前 150 个字符（刚好覆盖视觉模型输出的【全局摘要】），去除可能的换行符
        image_summary = extracted_image_text[:150].replace('\n', ' ').strip()

        if user_text:
            # 用户有提问 + 有图片 -> 拼合搜索词
            search_question = f"{user_text} (附图内容摘要: {image_summary})"
        else:
            # 用户没提问（只发了图） -> 直接用图片摘要去搜索
            search_question = image_summary
    else:
        # 纯文本提问
        search_question = user_text if user_text else "你好"

    # 🌟🌟🌟 5. 核心改造：组装 HumanMessage (方案二落地) 🌟🌟🌟
    assembled_content = user_text
    if extracted_image_text:
        # 将图片信息作为“系统旁白”悄悄塞进用户的提问中
        assembled_content = (
            f"{user_text}\n\n"
            f"---[后台系统提示：用户当前提问附带了图片，以下为视觉模型提取的图片信息]---\n"
            f"{extracted_image_text}\n"
            f"------------------------------------------------------------------"
        )
    # 🌟🌟🌟 6. 构建 LangGraph 初始状态 🌟🌟🌟
    # 废弃了原来的 get_initial_state(image_ctx=...)，直接将 HumanMessage 传入 messages 列表
    inputs = {
        "messages": [HumanMessage(content=assembled_content)],  # 触发 Annotated 的 add_messages 追加逻辑
        "question": search_question,  # 用于纯文本 RAG 检索
        "system_prompt": system_prompt.strip()  # 当前轮次的 System Prompt
        # 🔥 注意：image_context 字段已被彻底删除，因为信息已经融合进了 messages 历史中！
    }

    thread_id = f"{user_id}:{x_conversation_id}"
    config = {"configurable": {"thread_id": thread_id}}

    # 非流式处理 (如果不需要可以直接删除 if not block)
    if not request.stream:
        # 阻塞执行完整的图计算流
        final_state = await rag_engine.ainvoke(inputs, config=config)
        answer = final_state.get("generation", "未能生成有效的回答。")

        # 构造合规的 OpenAI 响应格式
        return JSONResponse(content={
            "id": f"chatcmpl-{uuid.uuid4()}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": request.model or "gemini-4-hydrogen",  # 透传前端请求的模型名
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": answer
                },
                "finish_reason": "stop"
            }]
        })

    # ================= 7. 流式响应生成器 =================
    async def openai_sse_generator():
        req_id = f"chatcmpl-{uuid.uuid4().hex}"
        created_time = int(time.time())
        model_name = request.model if request.model else "advanced-rag"

        def make_chunk(delta_content: dict, finish_reason: str = None) -> str:
            if "content" not in delta_content:
                delta_content["content"] = ""
            chunk = {
                "id": req_id, "object": "chat.completion.chunk", "created": created_time,
                "model": model_name,
                "choices": [{"index": 0, "delta": delta_content, "logprobs": None, "finish_reason": finish_reason}]
            }
            # 优化 2: 增加 separators 压缩无用空格，极致减小包体
            return f"data: {json.dumps(chunk, ensure_ascii=False, separators=(',', ':'))}\n\n"

        yield make_chunk({"role": "assistant", "content": ""})

        try:
            current_node = None

            async for event in rag_engine.astream_events(inputs, config=config, version="v2"):
                event_type = event["event"]

                if event_type == "on_chain_start":
                    name = event.get("name")
                    if name in RAG_STATUS_MAP:
                        current_node = name
                        yield make_chunk({"content": RAG_STATUS_MAP[name]})

                elif event_type == "on_chat_model_stream":
                    if "stream_ui" in event.get("tags", []):
                        chunk_data = event["data"]["chunk"].content

                        # 优化 3: 强化多模态数据结构的兜底处理
                        if isinstance(chunk_data, list):
                            parsed_chunk = []
                            for item in chunk_data:
                                if isinstance(item, dict):
                                    parsed_chunk.append(item.get("text", ""))
                                elif hasattr(item, "text"):
                                    parsed_chunk.append(getattr(item, "text", ""))
                                else:
                                    parsed_chunk.append(str(item))
                            chunk_data = "".join(parsed_chunk)

                        if isinstance(chunk_data, str) and chunk_data:
                            yield make_chunk({"content": chunk_data})

                elif event_type == "on_chain_end":
                    if event.get("name") == current_node:
                        current_node = None

            yield make_chunk({"content": ""}, finish_reason="stop")
            yield "data: [DONE]\n\n"

        except asyncio.CancelledError:
            # 优化 4: 静默处理客户端主动断开连接 (如点击停止生成)，避免触发异常回写
            logger.warning(f"Request {req_id} cancelled by client.")
            raise
        except Exception as e:
            logger.error(f"Streaming Exception: {str(e)}")
            yield make_chunk({"content": f"\n\n> ❌ **引擎中断**: {str(e)}"}, finish_reason="stop")
            yield "data: [DONE]\n\n"

    return StreamingResponse(openai_sse_generator(), media_type="text/event-stream")


# main.py 新增接口
class RpaRequest(BaseModel):
    task: str = Field(..., description="执行目标")
    dom_context: Optional[str] = Field(default=None, description="Win11 清理后的 DOM")
    ocr_boxes: Optional[List[dict]] = Field(default=None, description="PaddleOCR 坐标")
    image_base64: Optional[str] = Field(default=None, description="Base64 截图")


@app.post("/api/v1/rpa/decision")
async def invoke_rpa_decision(request: RpaRequest):
    inputs = request.model_dump()
    # 填充缺失的状态字段
    inputs["current_level"] = ""
    inputs["decision"] = None
    inputs["error"] = None

    final_state = await rpa_engine.ainvoke(inputs)

    return final_state.get("decision")


if __name__ == "__main__":
    import uvicorn

    # 使用字符串启动，方便 uvicorn 管理 lifespan
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)