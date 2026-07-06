"""
SkinScope 智能客服系统 - 企业微信接入模块
"""

from .bot import WeComBot, get_wecom_bot, start_wecom_bot

__all__ = ["WeComBot", "get_wecom_bot", "start_wecom_bot"]
