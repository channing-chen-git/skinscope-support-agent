"""
SkinScope 智能客服系统 - 企业微信 AI 机器人接入

使用 wecom-aibot-python-sdk 长连接方式
"""

import os
import time
import asyncio
import threading
from typing import Optional, Callable
from loguru import logger

from aibot import WSClient, WSClientOptions, generate_req_id


class WeComBot:
    """企业微信 AI 机器人"""

    def __init__(self, bot_id: str = None, secret: str = None):
        self.bot_id = bot_id or os.getenv("WECOM_BOT_ID", "")
        self.secret = secret or os.getenv("WECOM_BOT_SECRET", "")

        self._client: Optional[WSClient] = None
        self._message_handler: Optional[Callable] = None

    def set_message_handler(self, handler: Callable):
        """设置消息处理回调"""
        self._message_handler = handler

    def start(self) -> bool:
        """启动长连接"""
        try:
            options = WSClientOptions(
                bot_id=self.bot_id,
                secret=self.secret,
            )
            self._client = WSClient(options)

            # 注册文本消息处理
            @self._client.on('message.text')
            async def on_text(frame):
                await self._handle_text(frame)

            # 注册进入会话事件
            @self._client.on('event.enter_chat')
            async def on_enter_chat(frame):
                await self._client.reply_welcome(frame, {
                    'msgtype': 'text',
                    'text': {'content': '您好！我是SkinScope智能客服，有什么可以帮您的吗？'},
                })

            # 注册语音消息处理
            @self._client.on('message.voice')
            async def on_voice(frame):
                await self._handle_voice(frame)

            # 连接事件
            @self._client.on('authenticated')
            def on_auth():
                logger.info("企业微信认证成功")

            @self._client.on('disconnected')
            def on_disconnect(reason):
                logger.warning(f"企业微信断开: {reason}")

            @self._client.on('error')
            def on_error(error):
                logger.error(f"企业微信错误: {error}")

            # 后台线程启动
            thread = threading.Thread(target=self._client.run, daemon=True)
            thread.start()

            logger.info(f"企业微信机器人启动中 (Bot: {self.bot_id[:12]}...)")
            return True

        except Exception as e:
            logger.error(f"企微机器人启动失败: {e}")
            return False

    async def _handle_text(self, frame):
        """处理文本消息 — 流式推送到企微"""
        t0 = time.time()
        try:
            body = frame.get('body', {})
            content = body.get('text', {}).get('content', '')
            user_id = body.get('from', {}).get('userid', '')
            chat_type = body.get('chattype', 'single')

            # 群聊去掉@机器人前缀
            if chat_type == 'group' and '@' in content:
                content = content.split('@')[-1].strip()

            logger.info(f"[企微] 收到消息: {user_id} -> {content[:50]}")

            # 使用 service 层流式处理
            from service import process_message_stream

            stream_id = generate_req_id('stream')
            full_reply = ""
            first_chunk = True

            sent_len = 0
            for event in process_message_stream(
                session_id=f"wecom_{user_id}",
                user_id=user_id,
                user_name=user_id,
                message=content,
            ):
                if event["type"] == "token":
                    full_reply += event["content"]
                    # 每多攒 10 个字发一次完整累积文本
                    if len(full_reply) - sent_len >= 10:
                        await self._client.reply_stream(frame, stream_id, full_reply, False)
                        sent_len = len(full_reply)
                elif event["type"] == "done":
                    # 最后发送完整文本，finish=true 结束流
                    await self._client.reply_stream(frame, stream_id, full_reply, True)

            t1 = time.time()
            logger.info(f"[耗时] 企微流式回复: {t1-t0:.2f}s [{len(full_reply)} 字]")
            logger.info(f"企微回复: {full_reply[:80]}")

        except Exception as e:
            logger.error(f"文本消息处理异常: {e}")
            try:
                stream_id = generate_req_id('stream')
                await self._client.reply_stream(frame, stream_id, "抱歉，处理出错了，请稍后再试。", True)
            except Exception:
                pass

    async def _handle_voice(self, frame):
        """处理语音消息（企微已转为文本）"""
        try:
            body = frame.get('body', {})
            # 企微语音消息会自动转为文本
            content = body.get('voice', {}).get('content', '')
            user_id = body.get('from', {}).get('userid', '')

            logger.info(f"收到语音: {user_id} -> {content[:50]}")

            if self._message_handler:
                reply = await asyncio.to_thread(
                    self._message_handler,
                    user_id=user_id,
                    user_name=user_id,
                    message=content,
                    msg_type="voice",
                    raw_message=frame,
                )
                if reply:
                    stream_id = generate_req_id('stream')
                    await self._client.reply_stream(frame, stream_id, reply, True)

        except Exception as e:
            logger.error(f"语音消息处理异常: {e}")

    def stop(self):
        """停止连接"""
        if self._client:
            self._client.disconnect()
        logger.info("企业微信机器人已停止")


# 全局实例
_wecom_bot: Optional[WeComBot] = None


def get_wecom_bot() -> WeComBot:
    global _wecom_bot
    if _wecom_bot is None:
        _wecom_bot = WeComBot()
    return _wecom_bot


def start_wecom_bot(message_handler: Callable = None) -> bool:
    bot = get_wecom_bot()
    if message_handler:
        bot.set_message_handler(message_handler)
    return bot.start()
