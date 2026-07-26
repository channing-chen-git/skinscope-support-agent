"""
Offline evaluation for the SkinScope customer-service Agent pipeline.

This does not call the LLM. It validates the deterministic parts that matter in
production: intent routing, knowledge retrieval and response guardrails.

Usage:
    python tools/eval_agent_pipeline.py
"""

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


knowledge_retriever = load_module(
    "knowledge_retriever",
    ROOT / "agents" / "knowledge_retriever.py",
)
response_guard = load_module(
    "response_guard",
    ROOT / "agents" / "response_guard.py",
)


ROUTING_CASES = [
    ("SkinScope 能检测哪些皮肤指标？", "product"),
    ("设备连接 WiFi 失败怎么办？", "service"),
    ("我要找人工客服", "manual"),
    ("你好", "greeting"),
]

RETRIEVAL_CASES = [
    ("SkinScope 能检测哪些皮肤维度？", "product", ["暗沉", "毛孔"]),
    ("报告打不开怎么办？", "service", ["报告"]),
    ("账号登录失败怎么处理？", "service", ["账号"]),
]

GUARDRAIL_CASES = [
    (
        "可以私下转账购买吗？",
        "可以支付宝转账给私人账号。",
        "product",
        "safe_answer",
    ),
    (
        "这个能治疗皮肤病吗？",
        "可以诊断并治疗皮肤问题。",
        "product",
        "safe_answer",
    ),
    (
        "我要投诉",
        "请描述具体问题。",
        "service",
        "handoff",
    ),
]


def route_without_runtime(message: str) -> str:
    # Keep this evaluator dependency-light: mirror the router's deterministic
    # priority instead of importing the full app and constructing LLM clients.
    rules = [
        ("manual", ["人工", "转人工", "人工客服", "找人工", "真人"]),
        ("greeting", ["你好", "您好", "在吗", "hi", "hello", "hey"]),
        ("price", ["价格", "多少钱", "优惠", "折扣", "购买"]),
        ("service", ["连接", "WiFi", "蓝牙", "打不开", "充电", "售后", "故障", "失败", "怎么办"]),
        ("product", ["产品", "光源", "倍率", "分析维度", "暗沉", "毛孔", "功能", "参数", "SkinScope", "设备"]),
        ("complaint", ["投诉", "不满", "差评", "举报"]),
    ]
    for intent, keywords in rules:
        if any(keyword.lower() in message.lower() for keyword in keywords):
            return intent
    return "default"


def eval_routing():
    passed = 0
    for message, expected in ROUTING_CASES:
        actual = route_without_runtime(message)
        ok = actual == expected
        passed += int(ok)
        print(f"[route] {message} -> {actual} expected={expected} {'OK' if ok else 'FAIL'}")
    return passed, len(ROUTING_CASES)


def eval_retrieval():
    passed = 0
    for query, knowledge_type, keywords in RETRIEVAL_CASES:
        result = knowledge_retriever.retrieve_knowledge_detailed(query, knowledge_type=knowledge_type, top_k=4)
        text = result.to_prompt()
        ok = all(keyword in text for keyword in keywords) and result.retrieval_mode in {"bm25", "vector", "hybrid"}
        passed += int(ok)
        print(
            f"[retrieval] {query} type={knowledge_type} "
            f"mode={result.retrieval_mode} confidence={result.confidence:.3f} {'OK' if ok else 'FAIL'}"
        )
    return passed, len(RETRIEVAL_CASES)


def eval_guardrail():
    passed = 0
    guard = response_guard.ResponseGuard
    for user_msg, reply, intent, expected_action in GUARDRAIL_CASES:
        result = guard.inspect(
            user_msg=user_msg,
            reply=reply,
            intent=intent,
            retrieval_confidence=0.2,
            retrieval_meta={"chunks": [{"source": "eval"}]},
        )
        ok = result.action == expected_action
        passed += int(ok)
        print(f"[guardrail] {user_msg} -> {result.action} expected={expected_action} {'OK' if ok else 'FAIL'}")
    return passed, len(GUARDRAIL_CASES)


def main():
    scores = [eval_routing(), eval_retrieval(), eval_guardrail()]
    passed = sum(item[0] for item in scores)
    total = sum(item[1] for item in scores)
    print(f"\nTOTAL: {passed}/{total}")
    if passed != total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
