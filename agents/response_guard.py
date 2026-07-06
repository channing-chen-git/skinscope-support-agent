"""
Response guardrails for the SkinScope customer-service Agent.

This layer does not try to replace the LLM. It checks whether the generated
answer is safe, grounded enough for customer-service use, and appropriate for
handoff to a human agent.
"""

import re
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional


@dataclass
class GuardrailResult:
    reply: str
    action: str
    confidence: float
    reasons: List[str] = field(default_factory=list)

    def to_trace(self) -> Dict:
        payload = asdict(self)
        payload["reply"] = self.reply[:240]
        return payload


class ResponseGuard:
    SOURCE_LEAK_PATTERNS = ["知识库", "FAQ", "source:", "文件", "文档片段"]
    PAYMENT_RISK_PATTERNS = ["转账", "银行卡", "二维码付款", "私下付款", "支付宝转账", "微信转账"]
    MEDICAL_RISK_PATTERNS = ["诊断", "治疗", "治愈", "处方", "药物", "医院检查"]
    HUMAN_HANDOFF_PATTERNS = ["投诉", "差评", "举报", "赔偿", "退款", "人工", "真人"]

    @classmethod
    def inspect(
        cls,
        user_msg: str,
        reply: str,
        intent: str,
        retrieval_confidence: float = 0.0,
        retrieval_meta: Optional[Dict] = None,
    ) -> GuardrailResult:
        reasons: List[str] = []
        action = "answer"
        final_reply = (reply or "").strip()

        if not final_reply:
            reasons.append("empty_reply")
            return GuardrailResult(
                reply="抱歉，我暂时没有生成有效回复。请稍后再试，或联系人工客服。",
                action="fallback",
                confidence=0.0,
                reasons=reasons,
            )

        for pattern in cls.SOURCE_LEAK_PATTERNS:
            final_reply = final_reply.replace(pattern, "")

        if any(p in user_msg or p in final_reply for p in cls.PAYMENT_RISK_PATTERNS):
            reasons.append("payment_safety")
            action = "safe_answer"
            final_reply = "涉及付款、转账或账户安全时，请只通过官方渠道处理。不要向私人账户转账，也不要扫描非官方二维码。"

        if any(p in user_msg or p in final_reply for p in cls.MEDICAL_RISK_PATTERNS):
            reasons.append("medical_boundary")
            action = "safe_answer"
            final_reply = (
                "SkinScope 检测结果可作为皮肤状态参考，不构成医学诊断或治疗建议。"
                "如有明显不适、皮损或医疗问题，建议咨询专业医生。"
            )

        if any(p in user_msg for p in cls.HUMAN_HANDOFF_PATTERNS):
            reasons.append("handoff_recommended")
            action = "handoff"

        if intent in {"product", "service"} and retrieval_meta is not None and retrieval_confidence < 0.08:
            reasons.append("low_retrieval_confidence")
            if action == "answer":
                action = "clarify"
                final_reply = (
                    f"{final_reply}\n\n为了更准确地帮您处理，请补充设备型号、App 页面提示或具体报错现象。"
                )

        final_reply = re.sub(r"\n{3,}", "\n\n", final_reply).strip()
        confidence = min(1.0, max(retrieval_confidence, 0.35 if action == "answer" else 0.2))
        return GuardrailResult(
            reply=final_reply,
            action=action,
            confidence=confidence,
            reasons=reasons,
        )
