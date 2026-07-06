"""
SkinScope 智能客服系统 - API 路由

只保留聊天接口和健康检查
管理接口统一在 admin_routes.py
"""

import uuid
from typing import Dict, Optional
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
try:
    from loguru import logger
except ImportError:
    import logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

import json as json_lib

from core import intent_router, context_manager, image_processor

router = APIRouter(prefix="/api", tags=["客服 API"])


# ============ 数据模型 ============

class ChatRequest(BaseModel):
    """聊天请求"""
    session_id: Optional[str] = None
    user_id: str
    user_name: str = ""
    message: str = ""
    toggle_manual: bool = False

    def validate_message(self):
        if self.message and len(self.message) > 2000:
            raise ValueError("消息长度不能超过 2000 字符")


class ChatResponse(BaseModel):
    """聊天响应"""
    session_id: str
    reply: str
    intent: str
    is_manual_mode: bool
    trace_id: Optional[str] = None
    agent_trace: Optional[Dict] = None


# ============ 聊天接口 ============

@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """聊天接口"""
    # 输入校验
    if request.message and len(request.message) > 2000:
        raise HTTPException(status_code=400, detail="消息长度不能超过 2000 字符")
    if not request.message and not request.toggle_manual:
        raise HTTPException(status_code=400, detail="消息不能为空")

    try:
        from service import process_message

        session_id = request.session_id or str(uuid.uuid4())

        # 切换人工模式（通过 toggle_manual 参数）
        if request.toggle_manual:
            session = context_manager.get_or_create_session(
                session_id=session_id,
                user_id=request.user_id,
                user_name=request.user_name,
            )
            new_mode = not session["manual_mode"]
            context_manager.set_manual_mode(session_id, new_mode)
            mode_text = "已进入人工服务模式" if new_mode else "已切换为智能客服模式"
            return ChatResponse(
                session_id=session_id,
                reply=mode_text,
                intent="system",
                is_manual_mode=new_mode,
            )

        # 统一处理消息
        result = process_message(
            session_id=session_id,
            user_id=request.user_id,
            user_name=request.user_name,
            message=request.message,
        )

        return ChatResponse(
            session_id=session_id,
            reply=result["reply"],
            intent=result["intent"],
            is_manual_mode=result["is_manual_mode"],
            trace_id=result.get("trace_id"),
            agent_trace=result.get("agent_trace"),
        )

    except Exception as e:
        logger.error(f"聊天处理失败: {e}")
        raise HTTPException(status_code=500, detail="服务内部错误")


@router.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """流式聊天接口 — SSE"""
    if request.message and len(request.message) > 2000:
        raise HTTPException(status_code=400, detail="消息长度不能超过 2000 字符")
    if not request.message:
        raise HTTPException(status_code=400, detail="消息不能为空")

    from service import process_message_stream

    session_id = request.session_id or str(uuid.uuid4())

    async def generate():
        for event in process_message_stream(
            session_id=session_id,
            user_id=request.user_id,
            user_name=request.user_name,
            message=request.message,
        ):
            yield f"data: {json_lib.dumps(event, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/chat/with-image", response_model=ChatResponse)
async def chat_with_image(
    session_id: Optional[str] = Form(None),
    user_id: str = Form(...),
    user_name: str = Form(""),
    message: str = Form(""),
    image: UploadFile = File(...),
):
    """带图片的聊天接口"""
    try:
        image_bytes = await image.read()
        image_result = image_processor.process_image(image_bytes=image_bytes)

        if not image_result["success"]:
            raise HTTPException(status_code=400, detail="图片处理失败")

        session_id = session_id or str(uuid.uuid4())
        session = context_manager.get_or_create_session(
            session_id=session_id,
            user_id=user_id,
            user_name=user_name,
        )

        context_text = context_manager.get_context(session_id)
        intent, agent = intent_router.route(message, context_text)

        reply = agent.generate(
            user_msg=message,
            context=context_text,
            image_desc=image_result["description"],
        )

        context_manager.add_message(
            session_id, user_id, "user", message,
            content_type="text",
            metadata={"has_image": True, "image_description": image_result["description"]}
        )
        context_manager.add_message(session_id, "system", "assistant", reply)

        return ChatResponse(
            session_id=session_id,
            reply=reply,
            intent=intent,
            is_manual_mode=False,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"图片聊天处理失败: {e}")
        raise HTTPException(status_code=500, detail="服务内部错误")


@router.post("/chat/with-voice", response_model=ChatResponse)
async def chat_with_voice(
    session_id: Optional[str] = Form(None),
    user_id: str = Form(...),
    user_name: str = Form(""),
    message: str = Form(""),
    audio: UploadFile = File(...),
):
    """带语音的聊天接口"""
    try:
        from multimodal import get_voice_processor

        voice = get_voice_processor()
        if not voice.is_ready:
            raise HTTPException(status_code=503, detail="语音识别模块未就绪")

        audio_bytes = await audio.read()
        audio_format = audio.filename.split('.')[-1] if '.' in audio.filename else 'amr'

        voice_text = voice.transcribe_audio_data(audio_bytes, format=audio_format)
        if not voice_text:
            raise HTTPException(status_code=400, detail="语音识别失败")

        full_message = f"{message} [语音: {voice_text}]" if message else voice_text

        session_id = session_id or str(uuid.uuid4())
        session = context_manager.get_or_create_session(
            session_id=session_id,
            user_id=user_id,
            user_name=user_name,
        )

        context_text = context_manager.get_context(session_id)
        intent, agent = intent_router.route(full_message, context_text)

        reply = agent.generate(
            user_msg=full_message,
            context=context_text,
        )

        context_manager.add_message(
            session_id, user_id, "user", full_message,
            content_type="voice",
            metadata={"voice_text": voice_text, "audio_format": audio_format}
        )
        context_manager.add_message(session_id, "system", "assistant", reply)

        return ChatResponse(
            session_id=session_id,
            reply=reply,
            intent=intent,
            is_manual_mode=False,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"语音聊天处理失败: {e}")
        raise HTTPException(status_code=500, detail="服务内部错误")


# ============ 健康检查 ============

@router.get("/health")
async def health_check():
    """健康检查 — 检测各组件状态"""
    import sqlite3
    from config import config

    # 检查 Ollama
    ollama_ok = False
    try:
        import httpx
        async with httpx.AsyncClient(timeout=5) as client:
            resp = await client.get(f"{config.llm.api_base}/models")
            ollama_ok = resp.status_code == 200
    except Exception:
        pass

    # 检查数据库
    db_ok = False
    try:
        conn = sqlite3.connect(config.database.db_path, timeout=3)
        conn.execute("SELECT 1")
        conn.close()
        db_ok = True
    except Exception:
        pass

    status = "ok" if (ollama_ok and db_ok) else "degraded"
    return {
        "status": status,
        "ollama": ollama_ok,
        "database": db_ok,
        "vision_enabled": image_processor.enabled,
    }


# ============ 人工服务切换 ============

@router.post("/toggle-manual")
async def toggle_manual(
    session_id: str = "",
    user_id: str = "",
):
    """独立的人工服务切换端点（不走 LLM）"""
    if not session_id or not user_id:
        raise HTTPException(status_code=400, detail="需要 session_id 和 user_id")

    session = context_manager.get_or_create_session(
        session_id=session_id,
        user_id=user_id,
    )
    new_mode = not session["manual_mode"]
    context_manager.set_manual_mode(session_id, new_mode)

    return {
        "session_id": session_id,
        "is_manual_mode": new_mode,
        "message": "已进入人工服务模式" if new_mode else "已切换为智能客服模式",
    }


# ============ 知识库管理 ============

@router.post("/knowledge/refresh")
async def refresh_knowledge():
    """刷新知识库缓存（修改知识库文件后调用，无需重启服务）"""
    from agents.base_agent import clear_knowledge_cache
    clear_knowledge_cache()
    # 重新加载
    from agents.base_agent import get_all_knowledge
    knowledge = get_all_knowledge()
    return {
        "status": "ok",
        "message": f"知识库已刷新，共 {len(knowledge)} 字符",
    }
