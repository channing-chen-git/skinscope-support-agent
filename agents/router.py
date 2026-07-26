"""
SkinScope 智能客服系统 - 意图路由器

按意图选择不同风格的 Agent，知识库全部注入
"""

import re
import os
from typing import Dict
try:
    from loguru import logger
except ImportError:
    import logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

from .product_agent import ProductAgent
from .service_agent import ServiceAgent
from .default_agent import DefaultAgent
from .classify_agent import ClassifyAgent
from .base_agent import BaseAgent


class IntentRouter:
    """
    意图路由器：检测意图 → 选择对应风格的 Agent
    所有 Agent 共享完整知识库，区别在于回复风格
    """

    def __init__(self):
        self.agents: Dict[str, BaseAgent] = {
            "product": ProductAgent(),   # 产品咨询：内容丰富
            "service": ServiceAgent(),   # 售后服务：简洁精准
            "default": DefaultAgent(),   # 问候/其他：简短引导
        }
        self.classifier = ClassifyAgent()
        self.enable_llm_router = os.getenv("ENABLE_LLM_INTENT_ROUTER", "true").lower() == "true"

        self.keyword_rules = {
            "manual": {
                "keywords": ["人工", "转人工", "人工客服", "找人工", "真人"],
            },
            "greeting": {
                "keywords": ["你好", "您好", "在吗", "在不在", "hi", "hello", "hallo", "嗨", "哈喽", "hey"],
                "patterns": [r"^[你您好]", r"^hi", r"^hello", r"^hallo", r"^嗨", r"^哈喽", r"^hey"],
            },
            "price": {
                "keywords": ["价格", "多少钱", "优惠", "折扣", "促销", "活动", "便宜", "贵"],
                "patterns": [r"\d+元", r"能.*便宜", r"打.*折"],
            },
            "service": {
                "keywords": [
                    "连接", "配网", "WiFi", "蓝牙", "开不了机", "无法开机", "充电", "续航", "指示灯",
                    "画面", "模糊", "延迟", "卡顿", "漆黑", "黑点", "黑线", "灰尘", "清洁", "酒精",
                    "鸿蒙", "华为", "App", "闪退", "闪", "常亮", "慢闪", "快闪",
                    "返厂", "维修", "售后", "故障", "问题", "失败", "不了", "不行",
                    "坏了", "损坏", "不能用", "用不了", "出问题", "怎么办", "怎么解决",
                    "异常", "报错", "错误", "不正常", "有问题",
                ],
                "patterns": [
                    r"连接.*失败", r"怎么.*连接", r"无法.*开", r"开不了",
                    r"指示灯.*闪", r"画面.*模糊", r"怎么.*清洁", r"怎么.*充电",
                    r".*坏了.*怎么办", r".*不能用.*", r".*出问题.*",
                ],
            },
            "product": {
                "keywords": [
                    "产品", "光源", "倍率", "放大", "分析维度", "暗沉", "毛孔", "泛红",
                    "色斑", "水分", "皱纹", "出油", "偏振光", "紫外", "摄像头", "探头",
                    "功能", "参数", "规格", "型号", "SkinScope", "设备", "机器", "仪器",
                    "有哪些", "介绍", "了解", "咨询", "对比", "评测", "报告",
                    "收费", "价格", "多少钱", "账号", "开通", "登录", "店务",
                ],
                "patterns": [r"怎么用", r"有什么.*效果", r"适合.*吗", r"多少倍", r"能检测.*吗", r"什么.*型号", r"有哪些.*设备"],
            },
            "complaint": {
                "keywords": ["投诉", "不满", "差评", "骗人", "假货", "举报"],
                "patterns": [r"太.*差了", r"不满意"],
            },
        }

    MANUAL_REPLY = "如需人工服务，请联系：龙工，微信号 88888888"

    def get_agent(self, intent: str) -> BaseAgent:
        """根据意图获取对应 Agent"""
        return self.agents.get(intent, self.agents["default"])

    def detect_verbose(self, user_msg: str, context: str = "") -> Dict:
        """检测用户意图，并返回可解释路由信息。"""
        text_clean = re.sub(r'[^\w\u4e00-\u9fa5]', '', user_msg)
        candidates = []

        def score_intent(intent: str) -> None:
            rule = self.keyword_rules[intent]
            keywords = [kw for kw in rule.get("keywords", []) if kw in text_clean]
            patterns = [
                pattern
                for pattern in rule.get("patterns", [])
                if re.search(pattern, text_clean)
            ]
            score = len(keywords) * 2 + len(patterns) * 3
            if score:
                candidates.append({
                    "intent": intent,
                    "score": score,
                    "matched_keywords": keywords[:8],
                    "matched_patterns": patterns[:4],
                })

        priority = ["manual", "complaint", "service", "product", "price", "greeting"]
        for intent in priority:
            score_intent(intent)

        candidates.sort(key=lambda item: (-item["score"], priority.index(item["intent"])))
        if candidates:
            top = candidates[0]
            second_score = candidates[1]["score"] if len(candidates) > 1 else 0
            high_confidence = top["score"] >= 4 and top["score"] > second_score

            if top["intent"] in {"manual", "complaint"}:
                return {
                    "intent": "manual",
                    "strategy": "rule_safety_route",
                    "candidates": candidates,
                    "text_length": len(user_msg),
                }

            if high_confidence or not self.enable_llm_router:
                return {
                    "intent": top["intent"],
                    "strategy": "keyword_pattern_rule",
                    "candidates": candidates,
                    "text_length": len(user_msg),
                    "confidence": "high" if high_confidence else "rule_only",
                }

            llm_intent = self._classify_with_llm(user_msg, context)
            if llm_intent:
                return {
                    "intent": llm_intent,
                    "strategy": "hybrid_rule_llm_router",
                    "rule_intent": top["intent"],
                    "llm_intent": llm_intent,
                    "candidates": candidates,
                    "text_length": len(user_msg),
                    "confidence": "llm_fallback",
                }

            return {
                "intent": top["intent"],
                "strategy": "keyword_pattern_rule_low_confidence",
                "candidates": candidates,
                "text_length": len(user_msg),
                "confidence": "low",
            }

        llm_intent = self._classify_with_llm(user_msg, context)
        if llm_intent:
            return {
                "intent": llm_intent,
                "strategy": "llm_router_no_rule_hit",
                "candidates": [],
                "text_length": len(user_msg),
                "confidence": "llm_fallback",
            }

        return {
            "intent": "default",
            "strategy": "fallback_default",
            "candidates": [],
            "text_length": len(user_msg),
        }

    def _classify_with_llm(self, user_msg: str, context: str = "") -> str:
        if not self.enable_llm_router:
            return ""
        try:
            intent = self.classifier.classify(user_msg, context, allow_fallback=False)
        except Exception as exc:
            logger.warning(f"LLM 意图分类失败，使用规则兜底: {exc}")
            return ""
        return self._normalize_intent(intent)

    def _normalize_intent(self, intent: str) -> str:
        mapping = {
            "product": "product",
            "service": "service",
            "price": "product",
            "greeting": "default",
            "other": "default",
            "default": "default",
            "complaint": "manual",
            "manual": "manual",
        }
        return mapping.get((intent or "").lower().strip(), "")

    def detect(self, user_msg: str, context: str = "") -> str:
        """检测用户意图"""
        return self.detect_verbose(user_msg, context)["intent"]

    def route_verbose(self, user_msg: str, context: str = "") -> Dict:
        """路由并返回可观测 metadata。"""
        route_meta = self.detect_verbose(user_msg, context)
        intent = route_meta["intent"]
        agent = self.get_agent(intent)
        route_meta["coordinator"] = "RouterAgent"
        route_meta["selected_agent"] = agent.__class__.__name__
        route_meta["collaboration_pattern"] = "router -> specialist -> response_guard -> optional_handoff"
        logger.info(f"意图识别: {intent}")
        return {
            "intent": intent,
            "agent": agent,
            "agent_name": agent.__class__.__name__,
            "route_meta": route_meta,
        }

    def route(self, user_msg: str, context: str = "") -> tuple:
        result = self.route_verbose(user_msg, context)
        return result["intent"], result["agent"]

    def is_manual_intent(self, intent: str) -> bool:
        return intent == "manual"

    def get_manual_reply(self) -> str:
        return self.MANUAL_REPLY
