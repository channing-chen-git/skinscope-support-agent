"""
SkinScope 智能客服系统 - 核心单例管理

所有模块共享同一套组件实例，避免重复初始化
"""

from agents import IntentRouter
from context import ChatContextManager
from multimodal import ImageProcessor

# 全局单例
intent_router = IntentRouter()
context_manager = ChatContextManager()
image_processor = ImageProcessor()
