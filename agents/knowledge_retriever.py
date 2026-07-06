"""
Lightweight retrieval layer for SkinScope Agent.

The project intentionally keeps dependencies small, so this module implements a
BM25-like lexical retriever with only the Python standard library. It is enough
for a compact product FAQ knowledge base and can later be swapped for FAISS or
Chroma without changing BaseAgent.
"""

import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List

try:
    from loguru import logger
except ImportError:
    import logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)


KNOWLEDGE_DIR = Path(__file__).parent.parent / "knowledge"


@dataclass
class KnowledgeChunk:
    chunk_id: str
    source: str
    knowledge_type: str
    text: str
    tokens: List[str]


@dataclass
class RetrievedChunk:
    chunk_id: str
    source: str
    knowledge_type: str
    score: float
    text: str


@dataclass
class RetrievalResult:
    query: str
    knowledge_type: str
    top_k: int
    confidence: float
    chunks: List[RetrievedChunk]

    def to_prompt(self) -> str:
        parts = []
        for chunk in self.chunks:
            parts.append(f"[source: {chunk.source} score={chunk.score:.4f}]\n{chunk.text}")
        return "\n\n".join(parts)

    def to_trace(self) -> Dict:
        payload = asdict(self)
        payload["chunks"] = [
            {
                "chunk_id": c.chunk_id,
                "source": c.source,
                "knowledge_type": c.knowledge_type,
                "score": round(c.score, 4),
                "preview": c.text[:180],
            }
            for c in self.chunks
        ]
        return payload


_index_cache: Dict[str, List[KnowledgeChunk]] = {}


def _tokenize(text: str) -> List[str]:
    """Tokenize mixed Chinese/English text for lightweight retrieval."""
    text = text.lower()
    words = re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", text)
    bigrams = [
        text[i:i + 2]
        for i in range(max(len(text) - 1, 0))
        if re.match(r"[\u4e00-\u9fff]{2}", text[i:i + 2])
    ]
    return words + bigrams


def _type_dirs(knowledge_type: str) -> List[str]:
    mapping = {
        "product": ["products"],
        "service": ["faq", "account", "report"],
        "all": ["products", "faq", "account", "report"],
    }
    return mapping.get(knowledge_type, mapping["all"])


def _split_content(content: str, max_chars: int = 700) -> List[str]:
    blocks = [b.strip() for b in re.split(r"\n\s*\n|(?=^#{1,3}\s)", content, flags=re.MULTILINE) if b.strip()]
    chunks = []
    for block in blocks:
        if len(block) <= max_chars:
            chunks.append(block)
            continue
        lines = block.splitlines()
        current = []
        total = 0
        for line in lines:
            if total + len(line) > max_chars and current:
                chunks.append("\n".join(current).strip())
                current = []
                total = 0
            current.append(line)
            total += len(line)
        if current:
            chunks.append("\n".join(current).strip())
    return chunks


def build_index(knowledge_type: str = "all") -> List[KnowledgeChunk]:
    if knowledge_type in _index_cache:
        return _index_cache[knowledge_type]

    if not KNOWLEDGE_DIR.exists():
        logger.warning(f"知识库目录不存在: {KNOWLEDGE_DIR}")
        return []

    allowed_dirs = set(_type_dirs(knowledge_type))
    chunks: List[KnowledgeChunk] = []

    for file_path in sorted(KNOWLEDGE_DIR.rglob("*")):
        if file_path.suffix.lower() not in (".txt", ".md"):
            continue
        rel_path = file_path.relative_to(KNOWLEDGE_DIR)
        if not rel_path.parts or rel_path.parts[0] not in allowed_dirs:
            continue
        try:
            content = file_path.read_text(encoding="utf-8").strip()
        except Exception as exc:
            logger.error(f"读取知识文件失败 {file_path}: {exc}")
            continue
        for idx, text in enumerate(_split_content(content)):
            chunks.append(KnowledgeChunk(
                chunk_id=f"{rel_path.as_posix()}#{idx}",
                source=rel_path.as_posix(),
                knowledge_type=rel_path.parts[0],
                text=text,
                tokens=_tokenize(text),
            ))

    _index_cache[knowledge_type] = chunks
    logger.info(f"检索索引构建完成 type={knowledge_type}: {len(chunks)} chunks")
    return chunks


def retrieve_knowledge_detailed(query: str, knowledge_type: str = "all", top_k: int = 4) -> RetrievalResult:
    chunks = build_index(knowledge_type)
    if not chunks:
        return RetrievalResult(query, knowledge_type, top_k, 0.0, [])

    query_tokens = _tokenize(query)
    if not query_tokens:
        selected = [
            RetrievedChunk(
                chunk_id=chunk.chunk_id,
                source=chunk.source,
                knowledge_type=chunk.knowledge_type,
                score=0.0,
                text=chunk.text,
            )
            for chunk in chunks[:top_k]
        ]
        return RetrievalResult(query, knowledge_type, top_k, 0.0, selected)

    query_counter = Counter(query_tokens)
    doc_freq = Counter()
    for chunk in chunks:
        doc_freq.update(set(chunk.tokens))

    avg_len = sum(len(c.tokens) for c in chunks) / max(len(chunks), 1)
    k1 = 1.5
    b = 0.75
    scored = []

    for chunk in chunks:
        tf = Counter(chunk.tokens)
        score = 0.0
        doc_len = len(chunk.tokens) or 1
        for token, q_count in query_counter.items():
            if token not in tf:
                continue
            idf = math.log(1 + (len(chunks) - doc_freq[token] + 0.5) / (doc_freq[token] + 0.5))
            denom = tf[token] + k1 * (1 - b + b * doc_len / max(avg_len, 1))
            score += idf * (tf[token] * (k1 + 1) / denom) * q_count
        if score > 0:
            scored.append((score, chunk))

    scored.sort(key=lambda item: item[0], reverse=True)
    if scored:
        selected_pairs = scored[:top_k]
        best_score = selected_pairs[0][0]
    else:
        selected_pairs = [(0.0, chunk) for chunk in chunks[:top_k]]
        best_score = 0.0

    selected = [
        RetrievedChunk(
            chunk_id=chunk.chunk_id,
            source=chunk.source,
            knowledge_type=chunk.knowledge_type,
            score=float(score),
            text=chunk.text,
        )
        for score, chunk in selected_pairs
    ]
    confidence = min(1.0, best_score / 8.0) if best_score > 0 else 0.0
    return RetrievalResult(query, knowledge_type, top_k, confidence, selected)


def retrieve_knowledge(query: str, knowledge_type: str = "all", top_k: int = 4) -> str:
    return retrieve_knowledge_detailed(query, knowledge_type, top_k).to_prompt()


def clear_retriever_cache():
    _index_cache.clear()
