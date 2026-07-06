"""
SkinScope 智能客服系统 - 产品咨询 Agent
回复风格：内容丰富，可以适当展开介绍
"""

from pathlib import Path
from .base_agent import BaseAgent

PROMPTS_DIR = Path(__file__).parent.parent / "prompts"


def _load_prompt() -> str:
    prompt_file = PROMPTS_DIR / "product_prompt.txt"
    if prompt_file.exists():
        return prompt_file.read_text(encoding="utf-8").strip()
    return "你是 SkinScope 产品咨询专家，详细介绍产品功能和优势。"


class ProductAgent(BaseAgent):
    """产品咨询 Agent — 内容丰富，适当展开"""

    def __init__(self):
        super().__init__(system_prompt=_load_prompt())

    def get_intent(self) -> str:
        return "product"
