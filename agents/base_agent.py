"""
SkinScope 智能客服系统 - Agent 基类

负责 LLM 通信、知识库注入、消息构建、安全过滤
"""

import re
import json as json_module
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Dict, Optional
try:
    from openai import OpenAI
except ImportError:
    OpenAI = None
try:
    from loguru import logger
except ImportError:
    import logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
import requests as http_requests

from config import config
from .knowledge_retriever import retrieve_knowledge_detailed, clear_retriever_cache
from .response_guard import ResponseGuard

# 知识库目录
KNOWLEDGE_DIR = Path(__file__).parent.parent / "knowledge"


def load_knowledge_by_type(knowledge_type: str = "all") -> str:
    """
    按类型加载知识库

    Args:
        knowledge_type: "product" | "service" | "all"
            - product: 只加载产品信息（参数、功能、使用方法）
            - service: 只加载 FAQ（故障排查、售后问题）
            - all: 全部加载
    """
    if not KNOWLEDGE_DIR.exists():
        logger.warning(f"知识库目录不存在: {KNOWLEDGE_DIR}")
        return ""

    # 目录与类型的映射
    type_mapping = {
        "product": ["products"],
        "service": ["faq", "account", "report"],
        "all": ["products", "faq", "account", "report"],
    }
    allowed_dirs = type_mapping.get(knowledge_type, ["products", "faq", "account", "report"])

    parts = []
    for file_path in sorted(KNOWLEDGE_DIR.rglob("*")):
        if file_path.suffix not in (".txt", ".md"):
            continue
        # 检查文件是否在允许的目录下
        rel_path = file_path.relative_to(KNOWLEDGE_DIR)
        if not any(rel_path.parts[0] == d for d in allowed_dirs):
            continue
        try:
            content = file_path.read_text(encoding="utf-8").strip()
            if content:
                parts.append(content)
        except Exception as e:
            logger.error(f"读取知识库文件失败 {file_path}: {e}")

    knowledge = "\n\n".join(parts)
    logger.info(f"知识库加载完成 (type={knowledge_type}): {len(parts)} 个文件, {len(knowledge)} 字符")
    return knowledge


# 按类型缓存
_knowledge_cache: dict = {}


def get_knowledge(knowledge_type: str = "all") -> str:
    """获取知识库内容（按类型懒加载 + 缓存）"""
    if knowledge_type not in _knowledge_cache:
        _knowledge_cache[knowledge_type] = load_knowledge_by_type(knowledge_type)
    return _knowledge_cache[knowledge_type]


def get_all_knowledge() -> str:
    """获取全部知识库内容（兼容旧调用）"""
    return get_knowledge("all")


def clear_knowledge_cache():
    """清空知识缓存和检索索引，供热更新接口调用。"""
    _knowledge_cache.clear()
    clear_retriever_cache()


class BaseAgent(ABC):
    """Agent 基类"""

    # 子类可覆盖，控制注入哪部分知识
    knowledge_type = "all"  # "product" | "service" | "all"

    def __init__(self, system_prompt: str):
        self.system_prompt = system_prompt
        self._last_retrieval = {}
        self._last_guardrail = {}
        self.client = None
        if OpenAI is not None:
            self.client = OpenAI(
                api_key=config.llm.api_key,
                base_url=config.llm.api_base,
                max_retries=0,
            )
        self.model_name = config.llm.model_name

    def generate(
        self,
        user_msg: str,
        context: str,
        image_desc: str = "",
        **kwargs
    ) -> str:
        """
        生成回复（非流式）

        Args:
            user_msg: 用户消息
            context: 对话历史
            image_desc: 图像描述（多模态）
        """
        if self.client is None:
            if config.llm.require_api:
                raise RuntimeError("OpenAI SDK is not installed and REQUIRE_LLM=true")
            logger.error("OpenAI SDK is not installed; returning default reply.")
            return self._apply_response_guard(user_msg, self._get_default_reply(user_msg))

        messages = self._build_messages(user_msg, context, image_desc)

        timeout = float(getattr(config.llm, "timeout", 60))
        retries = max(0, int(getattr(config.llm, "retries", 2)))
        last_error = None
        try:
            response = None
            for attempt in range(retries + 1):
                try:
                    response = self.client.chat.completions.create(
                        model=self.model_name,
                        messages=messages,
                        temperature=config.llm.temperature,
                        max_tokens=config.llm.max_tokens,
                        top_p=config.llm.top_p,
                        presence_penalty=config.llm.presence_penalty,
                        timeout=timeout,
                        extra_body={
                            "top_k": config.llm.top_k,
                            "repeat_penalty": config.llm.repeat_penalty,
                            "think": False,
                        },
                    )
                    break
                except Exception as e:
                    last_error = e
                    if attempt >= retries:
                        raise
                    logger.warning(f"LLM 调用失败，准备重试 {attempt + 1}/{retries}: {e}")
                    time.sleep(1.5 * (attempt + 1))

            if response is None:
                raise RuntimeError(f"LLM request failed: {last_error}")
            reply = response.choices[0].message.content

            if not reply:
                if config.llm.require_api:
                    raise RuntimeError("LLM returned empty content")
                logger.warning("模型返回空内容")
                return self._get_default_reply(user_msg)

            logger.debug(f"原始回复长度: {len(reply)}")

            # 过滤 Qwen3.5 思考过程 <think> 标签
            reply = re.sub(r'<think>.*?</think>', '', reply, flags=re.DOTALL).strip()
            if '<think>' in reply:
                reply = reply.split('<think>')[0].strip()

            if not reply or len(reply) < 2:
                if config.llm.require_api:
                    raise RuntimeError("LLM reply became empty after filtering")
                logger.warning(f"过滤后回复为空")
                return self._get_default_reply(user_msg)

            return self._apply_response_guard(user_msg, reply)

        except Exception as e:
            logger.error(f"LLM 调用失败: {e}")
            if config.llm.require_api:
                raise
            return self._apply_response_guard(user_msg, self._get_default_reply(user_msg))

    def generate_stream(self, user_msg: str, context: str, image_desc: str = ""):
        """
        流式生成回复 — 逐 token yield（使用 Ollama 原生 API）

        用法:
            for chunk in agent.generate_stream(...):
                yield chunk  # str
        """
        messages = self._build_messages(user_msg, context, image_desc)

        # Ollama 原生 chat API（OpenAI SDK 的 stream 兼容性有问题）
        api_url = f"{config.llm.api_base.rstrip('/v1')}/api/chat"
        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": True,
            "think": False,
            "options": {
                "temperature": config.llm.temperature,
                "num_predict": config.llm.max_tokens,
                "top_p": config.llm.top_p,
                "top_k": config.llm.top_k,
                "presence_penalty": config.llm.presence_penalty,
                "repeat_penalty": config.llm.repeat_penalty,
            },
        }

        try:
            response = http_requests.post(
                api_url,
                json=payload,
                stream=True,
                timeout=30,
            )
            response.raise_for_status()

            full_reply = ""
            for line in response.iter_lines(decode_unicode=True):
                if not line:
                    continue
                try:
                    chunk = json_module.loads(line)
                    content = chunk.get("message", {}).get("content", "")
                    if content:
                        full_reply += content
                        yield content
                except json_module.JSONDecodeError:
                    continue

            # 清理 think 标签
            if "<think>" in full_reply:
                full_reply = re.sub(r'<think>.*?</think>', '', full_reply, flags=re.DOTALL).strip()
                if '<think>' in full_reply:
                    full_reply = full_reply.split('<think>')[0].strip()

        except Exception as e:
            logger.error(f"LLM 流式调用失败: {e}")
            yield "抱歉，系统暂时无法回复，请稍后再试。"

    def _get_default_reply(self, user_msg: str) -> str:
        """当模型返回空时的兜底回复"""
        keywords_replies = {
            "你好": "您好！我是 SkinScope 智能客服助手，很高兴为您服务。请问有什么可以帮您？",
            "您好": "您好！我是 SkinScope 智能客服助手，很高兴为您服务。请问有什么可以帮您？",
            "WiFi": "关于设备连接问题，请检查：1. WiFi名称和密码是否正确 2. 蓝牙是否授权 3. 设备指示灯状态",
            "连接": "关于设备连接问题，请检查：1. WiFi名称和密码是否正确 2. 蓝牙是否授权 3. 设备指示灯状态",
            "检测": "SkinScope 可以检测 7 个维度：暗沉、毛孔、泛红、色斑、水分、皱纹、出油",
            "价格": "关于价格信息，建议您联系销售代表或访问官方网站获取最新报价。",
        }
        for keyword, reply in keywords_replies.items():
            if keyword in user_msg:
                return reply
        return "感谢您的咨询。请问您是想了解 SkinScope 设备的产品信息，还是遇到了使用问题？"

    def _build_messages(
        self,
        user_msg: str,
        context: str,
        image_desc: str,
    ) -> List[Dict]:
        """构建消息列表 — 知识库全量注入"""

        # ContextManager already compresses long sessions; this is a final prompt-size guard.
        max_context_chars = max(1000, getattr(config.context, "max_context_chars", 4000))
        if len(context) > max_context_chars:
            lines = context.split("\n")
            truncated = []
            total = 0
            for line in reversed(lines):
                if total + len(line) + 1 > max_context_chars:
                    break
                truncated.append(line)
                total += len(line) + 1
            context = "\n".join(reversed(truncated))

        # 按 Agent 类型检索相关知识，避免把无关 FAQ 全量塞进上下文。
        retrieval = retrieve_knowledge_detailed(
            query=user_msg,
            knowledge_type=self.knowledge_type,
            top_k=config.knowledge.top_k,
        )
        self._last_retrieval = retrieval.to_trace()
        knowledge = retrieval.to_prompt()
        if not knowledge:
            knowledge = get_knowledge(self.knowledge_type)
            self._last_retrieval = {
                "query": user_msg,
                "knowledge_type": self.knowledge_type,
                "top_k": config.knowledge.top_k,
                "confidence": 0.0,
                "chunks": [],
                "fallback": "full_knowledge",
            }

        system_content = f"""回复时直接回答问题，不要提及"知识库"、"FAQ"、"文件"、"文档"等内部术语，不要暴露信息来源。默认使用中文回复，如果用户用英文提问则用英文回复。

{self.system_prompt}

【对话历史】
{context}

【与你当前问题最相关的产品知识】
{knowledge}
"""

        if image_desc:
            system_content += f"\n【用户发送的图片内容】\n{image_desc}\n"

        return [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_msg},
        ]

    def _safety_filter(self, text: str) -> str:
        """安全过滤 — 只拦截金融诈骗相关"""
        blocked_phrases = ["支付宝转账", "银行卡号", "线下转账", "扫二维码付款"]
        if any(p in text for p in blocked_phrases):
            return "[安全提醒] 请通过官方渠道沟通，保护您的账户安全。"
        return text

    def _apply_response_guard(self, user_msg: str, reply: str) -> str:
        guarded = ResponseGuard.inspect(
            user_msg=user_msg,
            reply=self._safety_filter(reply),
            intent=self.get_intent(),
            retrieval_confidence=self._last_retrieval.get("confidence", 0.0),
            retrieval_meta=self._last_retrieval,
        )
        self._last_guardrail = guarded.to_trace()
        return guarded.reply

    def get_runtime_metadata(self) -> Dict:
        """Return retrieval and guardrail metadata for trace/evaluation."""
        return {
            "retrieval": self._last_retrieval,
            "guardrail": self._last_guardrail,
        }

    @abstractmethod
    def get_intent(self) -> str:
        """返回此 Agent 处理的意图类型"""
        pass
