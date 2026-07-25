"""
SkinScope 智能客服系统 - Agent 模块

三个 Agent 共享完整知识库，区别在于回复风格：
- ProductAgent: 产品咨询，内容丰富
- ServiceAgent: 售后服务，简洁精准
- DefaultAgent: 问候/通用，简短引导
"""

from .base_agent import BaseAgent
from .product_agent import ProductAgent
from .service_agent import ServiceAgent
from .default_agent import DefaultAgent
from .langgraph_workflow import SkinScopeSupportGraph
from .router import IntentRouter

__all__ = [
    "BaseAgent",
    "ProductAgent",
    "ServiceAgent",
    "DefaultAgent",
    "SkinScopeSupportGraph",
    "IntentRouter",
]
