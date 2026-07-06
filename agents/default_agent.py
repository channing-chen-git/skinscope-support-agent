"""
SkinScope 智能客服系统 - 默认客服 Agent
"""

from pathlib import Path
from .base_agent import BaseAgent

PROMPTS_DIR = Path(__file__).parent.parent / "prompts"


def _load_prompt() -> str:
    """从 prompts/default_prompt.txt 加载 prompt"""
    prompt_file = PROMPTS_DIR / "default_prompt.txt"
    if prompt_file.exists():
        return prompt_file.read_text(encoding="utf-8").strip()
    # fallback
    return """你是 SkinScope的智能客服助手，负责接待客户的一般咨询。
热情友好地回答问题，必要时引导客户提出具体问题。"""


class DefaultAgent(BaseAgent):
    """默认客服 Agent"""

    def __init__(self):
        super().__init__(system_prompt=_load_prompt())

    def get_intent(self) -> str:
        return "default"
