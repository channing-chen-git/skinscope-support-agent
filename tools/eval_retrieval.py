"""
Evaluate SkinScope knowledge retrieval without calling the LLM.

Usage:
    python tools/eval_retrieval.py
"""

import sys
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

retriever_path = ROOT / "agents" / "knowledge_retriever.py"
spec = importlib.util.spec_from_file_location("knowledge_retriever", retriever_path)
knowledge_retriever = importlib.util.module_from_spec(spec)
spec.loader.exec_module(knowledge_retriever)
retrieve_knowledge = knowledge_retriever.retrieve_knowledge


CASES = [
    ("SkinScope可以检测哪些皮肤维度？", "product", ["暗沉", "毛孔", "泛红", "色斑"]),
    ("设备连接不上 WiFi 怎么办？", "service", ["WiFi", "蓝牙", "指示灯"]),
    ("报告生成失败怎么办？", "service", ["报告"]),
    ("充电多久可以用？", "product", ["充电", "续航"]),
]


def main():
    passed = 0
    for query, knowledge_type, keywords in CASES:
        text = retrieve_knowledge(query, knowledge_type=knowledge_type, top_k=4)
        ok = any(keyword.lower() in text.lower() for keyword in keywords)
        passed += int(ok)
        print("=" * 70)
        print(f"QUERY: {query}")
        print(f"TYPE : {knowledge_type}")
        print(f"PASS : {ok}")
        print(text[:600].replace("\n", " "))
    print("=" * 70)
    print(f"Retrieval pass rate: {passed}/{len(CASES)} = {passed / len(CASES):.2%}")


if __name__ == "__main__":
    main()
