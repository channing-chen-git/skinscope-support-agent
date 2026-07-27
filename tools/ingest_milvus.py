"""Offline Milvus ingestion for SkinScope RAG knowledge chunks.

Run this when documents are uploaded or updated. Online chat requests should
only search Milvus and should not upsert the whole knowledge base every time.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.knowledge_retriever import ingest_knowledge_to_milvus


def main() -> None:
    knowledge_type = sys.argv[1] if len(sys.argv) > 1 else "all"
    result = ingest_knowledge_to_milvus(knowledge_type)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
