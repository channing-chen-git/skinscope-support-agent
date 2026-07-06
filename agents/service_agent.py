"""
SkinScope 智能客服系统 - 售后服务 Agent
回复风格：简洁精准，只回答用户问的问题，不扩展
"""

from pathlib import Path
from .base_agent import BaseAgent

PROMPTS_DIR = Path(__file__).parent.parent / "prompts"


def _load_prompt() -> str:
    prompt_file = PROMPTS_DIR / "service_prompt.txt"
    if prompt_file.exists():
        return prompt_file.read_text(encoding="utf-8").strip()
    return "你是 SkinScope 售后服务专家，简洁回答用户的具体问题。"


class ServiceAgent(BaseAgent):
    """售后服务 Agent — 简洁精准，不扩展"""

    def __init__(self):
        super().__init__(system_prompt=_load_prompt())

    def get_intent(self) -> str:
        return "service"
