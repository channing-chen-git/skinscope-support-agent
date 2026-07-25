"""
SkinScope 智能客服系统 - 业务逻辑层

统一处理聊天流程，消除 main.py 和 routes.py 的重复代码
"""

try:
    from loguru import logger
except ImportError:
    import logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

from core import intent_router, context_manager
from agents.langgraph_workflow import SkinScopeSupportGraph


support_graph = SkinScopeSupportGraph(intent_router=intent_router, context_manager=context_manager)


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
    result = support_graph.invoke(
        session_id=session_id,
        user_id=user_id,
        user_name=user_name,
        message=message,
    )
    logger.info(f"[LangGraph] intent={result['intent']} manual={result['is_manual_mode']}")
    return result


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
