"""
SkinScope 智能客服系统 - 业务逻辑层

统一处理聊天流程，消除 main.py 和 routes.py 的重复代码
"""

import time
try:
    from loguru import logger
except ImportError:
    import logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

from core import intent_router, context_manager
from agents.agent_trace import AgentTrace


def process_message(
    session_id: str,
    user_id: str,
    user_name: str,
    message: str,
) -> dict:
    """
    统一的消息处理流程

    Returns:
        dict: {reply, intent, is_manual_mode}
    """
    t0 = time.time()
    trace = AgentTrace.create(session_id=session_id, user_id=user_id, message=message)

    # 获取或创建会话
    session = context_manager.get_or_create_session(
        session_id=session_id,
        user_id=user_id,
        user_name=user_name,
    )

    # 检查人工模式
    if session["manual_mode"]:
        context_manager.add_message(session_id, user_id, "user", message)
        trace.mark_route("manual", "ManualHandoff", {"strategy": "session_manual_mode"})
        trace.finish("manual")
        trace_path = trace.save()
        return {
            "reply": "[人工服务中] 请等待人工客服回复...",
            "intent": "manual",
            "is_manual_mode": True,
            "trace_id": trace.trace_id,
            "trace_path": trace_path,
            "agent_trace": trace.finish("manual"),
        }

    # 获取对话历史
    context_text = context_manager.get_context(session_id)

    # 意图识别
    route_result = intent_router.route_verbose(message, context_text)
    intent = route_result["intent"]
    agent = route_result["agent"]
    trace.mark_route(intent, route_result["agent_name"], route_result["route_meta"])
    t1 = time.time()

    # 人工服务：直接返回联系信息，不走 LLM
    if intent_router.is_manual_intent(intent):
        reply = intent_router.get_manual_reply()
    else:
        # 生成回复
        reply = agent.generate(
            user_msg=message,
            context=context_text,
        )
        runtime_meta = agent.get_runtime_metadata()
        trace.mark_retrieval(runtime_meta.get("retrieval"))
        trace.mark_guardrail(runtime_meta.get("guardrail"))
    t2 = time.time()
    trace.mark_latency("route", t0, t1)
    trace.mark_latency("generate", t1, t2)
    trace.mark_latency("total", t0, t2)

    # 保存消息
    context_manager.add_message(session_id, user_id, "user", message)
    context_manager.add_message(session_id, "system", "assistant", reply)

    logger.info(f"[耗时] 路由: {t1-t0:.2f}s | LLM: {t2-t1:.2f}s | 总计: {t2-t0:.2f}s")
    trace.finish("success")
    trace_path = trace.save()

    return {
        "reply": reply,
        "intent": intent,
        "is_manual_mode": False,
        "trace_id": trace.trace_id,
        "trace_path": trace_path,
        "agent_trace": trace.finish("success"),
    }


def process_message_stream(session_id: str, user_id: str, user_name: str, message: str):
    """
    流式消息处理 — 逐 token yield dict

    Yields:
        dict: {"type": "token", "content": "..."} 或 {"type": "done", "reply": "...", "intent": "..."}
    """
    session = context_manager.get_or_create_session(
        session_id=session_id,
        user_id=user_id,
        user_name=user_name,
    )

    if session["manual_mode"]:
        context_manager.add_message(session_id, user_id, "user", message)
        yield {"type": "done", "reply": "[人工服务中] 请等待人工客服回复...", "intent": "manual", "is_manual_mode": True}
        return

    context_text = context_manager.get_context(session_id)
    intent, agent = intent_router.route(message, context_text)

    if intent_router.is_manual_intent(intent):
        reply = intent_router.get_manual_reply()
        context_manager.add_message(session_id, user_id, "user", message)
        context_manager.add_message(session_id, "system", "assistant", reply)
        yield {"type": "done", "reply": reply, "intent": intent, "is_manual_mode": False}
        return

    # 流式生成
    full_reply = ""
    for token in agent.generate_stream(user_msg=message, context=context_text):
        full_reply += token
        yield {"type": "token", "content": token}

    # 保存消息
    context_manager.add_message(session_id, user_id, "user", message)
    context_manager.add_message(session_id, "system", "assistant", full_reply)

    yield {"type": "done", "reply": full_reply, "intent": intent, "is_manual_mode": False}
