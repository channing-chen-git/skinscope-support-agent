"""
SkinScope 智能客服系统 - 意图分类 Agent
"""

from pathlib import Path
from typing import List, Dict
try:
    from loguru import logger
except ImportError:
    import logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

from .base_agent import BaseAgent

PROMPTS_DIR = Path(__file__).parent.parent / "prompts"


def _load_classify_prompt() -> str:
    """从 prompts/classify_prompt.txt 加载分类 prompt"""
    prompt_file = PROMPTS_DIR / "classify_prompt.txt"
    if prompt_file.exists():
        return prompt_file.read_text(encoding="utf-8").strip()
    # fallback
    return """你是 SkinScope的意图分类专家。根据用户消息，判断意图类别。
可选：product, service, price, complaint, greeting, other。
请只回复意图类别名称。"""


CLASSIFY_PROMPT = _load_classify_prompt()


class ClassifyAgent(BaseAgent):
    """意图分类 Agent"""

    def __init__(self):
        super().__init__(system_prompt=CLASSIFY_PROMPT)

    def get_intent(self) -> str:
        return "classify"

    def classify(self, user_msg: str, context: str, allow_fallback: bool = True) -> str:
        """分类用户意图"""
        if self.client is None:
            return self._fallback_classify(user_msg) if allow_fallback else ""
        try:
            messages = [
                {"role": "system", "content": CLASSIFY_PROMPT},
                {"role": "user", "content": f"历史上下文：{context}\n\n请分类以下消息的意图：{user_msg}"},
            ]

            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=0.1,
                max_tokens=50,
                top_p=0.9,
                timeout=3,
            )

            reply = response.choices[0].message.content

            if not reply:
                logger.warning("LLM 分类返回空内容")
                return self._fallback_classify(user_msg) if allow_fallback else ""

            # 过滤 think 标签
            import re
            reply = re.sub(r'<think>.*?</think>', '', reply, flags=re.DOTALL).strip()
            if '<think>' in reply:
                reply = reply.split('<think>')[0].strip()

            intent = reply.strip().lower()
            valid_intents = ["product", "service", "price", "complaint", "greeting", "other"]

            for valid in valid_intents:
                if valid in intent:
                    return valid

            return self._fallback_classify(user_msg) if allow_fallback else ""

        except Exception as e:
            logger.error(f"LLM 分类失败: {e}")
            return self._fallback_classify(user_msg) if allow_fallback else ""

    def _fallback_classify(self, user_msg: str) -> str:
        """兜底分类：基于简单规则"""
        text = user_msg.lower()

        if any(w in text for w in ["你好", "您好", "在吗", "hi", "hello"]):
            return "greeting"
        if any(w in text for w in ["价格", "多少钱", "优惠", "便宜"]):
            return "price"
        if any(w in text for w in ["投诉", "不满", "差评", "骗人"]):
            return "complaint"
        if any(w in text for w in ["连接", "wifi", "蓝牙", "故障", "坏了", "问题", "怎么办"]):
            return "service"
        if any(w in text for w in ["产品", "检测", "功能", "参数", "设备"]):
            return "product"

        return "other"
