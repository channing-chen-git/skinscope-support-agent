"""
Lightweight retrieval layer for SkinScope Agent.

The project keeps a runnable local path, while exposing a production-oriented
Milvus vector backend. Retrieval combines BM25-like lexical matching with either
LocalVectorStore or Milvus vector search, then records score details in trace.
"""

import math
import os
import re
import hashlib
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

try:
    from loguru import logger
except ImportError:
    import logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)


KNOWLEDGE_DIR = Path(__file__).parent.parent / "knowledge"
GENERIC_QUERY_TERMS = {
    "怎么",
    "怎么办",
    "失败",
    "设备",
    "可以",
    "哪些",
    "多久",
    "使用",
    "连接",
    "问题",
    "处理",
    "解决",
}

QUERY_EXPANSIONS = {
    "wifi": ["wi-fi", "无线", "联网", "网络", "配网"],
    "wi-fi": ["wifi", "无线", "联网", "网络", "配网"],
    "连接": ["配网", "联网", "蓝牙", "网络"],
    "配网": ["连接", "联网", "wifi", "网络"],
    "报告": ["检测报告", "生成报告", "评分", "分析结果"],
    "维度": ["分析维度", "检测维度", "暗沉", "毛孔", "泛红", "色斑", "水分", "皱纹", "出油"],
    "皮肤维度": ["分析维度", "检测维度", "暗沉", "毛孔", "泛红", "色斑", "水分", "皱纹", "出油"],
    "账号": ["登录", "验证码", "开通", "账户"],
    "登录": ["账号", "验证码", "账户"],
    "充电": ["续航", "电量", "充电时间"],
    "人工": ["客服", "真人", "转人工"],
    "投诉": ["人工", "差评", "赔偿", "退款"],
}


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
    score_details: Dict[str, float] = field(default_factory=dict)


@dataclass
class RetrievalResult:
    query: str
    knowledge_type: str
    top_k: int
    confidence: float
    chunks: List[RetrievedChunk]
    retrieval_mode: str = "hybrid"
    vector_backend: str = "local"
    rerank_enabled: bool = False
    candidate_count: int = 0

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
                "score_details": {
                    key: round(value, 4)
                    for key, value in c.score_details.items()
                },
                "preview": c.text[:180],
            }
            for c in self.chunks
        ]
        return payload


_index_cache: Dict[str, List[KnowledgeChunk]] = {}
_vector_store_cache: Dict[str, object] = {}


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


def _expand_query_tokens(query: str, tokens: List[str]) -> List[str]:
    expanded = list(tokens)
    lowered = query.lower()
    for key, values in QUERY_EXPANSIONS.items():
        if key in lowered or key in tokens:
            for value in values:
                expanded.extend(_tokenize(value))
    return expanded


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
            content = file_path.read_text(encoding="utf-8-sig").strip()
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


class LocalVectorStore:
    """Dependency-light vector-store adapter used by the RAG retriever."""

    def __init__(self, chunks: List[KnowledgeChunk]):
        self.chunks = chunks
        self.doc_freq = Counter()
        for chunk in chunks:
            self.doc_freq.update(set(chunk.tokens))

    def search(self, query_tokens: List[str]) -> Dict[str, float]:
        query_vector = self._weighted_vector(query_tokens)
        if not query_vector:
            return {}
        scores = {}
        for chunk in self.chunks:
            score = self._cosine(query_vector, self._weighted_vector(chunk.tokens))
            if score > 0:
                scores[chunk.chunk_id] = score
        return scores

    def _weighted_vector(self, tokens: List[str]) -> Dict[str, float]:
        tf = Counter(tokens)
        total_docs = max(len(self.chunks), 1)
        vector = {}
        for token, count in tf.items():
            idf = math.log(1 + total_docs / (1 + self.doc_freq.get(token, 0)))
            vector[token] = (1 + math.log(count)) * idf
        return vector

    def _cosine(self, left: Dict[str, float], right: Dict[str, float]) -> float:
        shared = set(left) & set(right)
        if not shared:
            return 0.0
        dot = sum(left[token] * right[token] for token in shared)
        left_norm = math.sqrt(sum(value * value for value in left.values()))
        right_norm = math.sqrt(sum(value * value for value in right.values()))
        if left_norm == 0 or right_norm == 0:
            return 0.0
        return dot / (left_norm * right_norm)


def _embedding_dim() -> int:
    return int(os.getenv("MILVUS_VECTOR_DIM", "256"))


def _hash_embedding(tokens: List[str], dim: Optional[int] = None) -> List[float]:
    """Create a deterministic dense vector for local/Milvus demos.

    Production can replace this with bge/text2vec/OpenAI embeddings without
    changing the retriever interface.
    """
    dim = dim or _embedding_dim()
    vector = [0.0] * dim
    for token, count in Counter(tokens).items():
        digest = hashlib.md5(token.encode("utf-8")).hexdigest()
        bucket = int(digest[:8], 16) % dim
        sign = 1.0 if int(digest[8:10], 16) % 2 == 0 else -1.0
        vector[bucket] += sign * (1 + math.log(count))
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return vector
    return [value / norm for value in vector]


class MilvusVectorStore:
    """Optional Milvus vector backend for production-like RAG search."""

    def __init__(self, chunks: List[KnowledgeChunk], auto_upsert: bool = False):
        self.chunks = chunks
        self.collection = os.getenv("MILVUS_COLLECTION", "skinscope_knowledge")
        self.dim = _embedding_dim()
        self.client = self._connect()
        self._ensure_collection()
        if auto_upsert:
            self.upsert_chunks()

    def search(self, query_tokens: List[str]) -> Dict[str, float]:
        query_vector = _hash_embedding(query_tokens, self.dim)
        results = self.client.search(
            collection_name=self.collection,
            data=[query_vector],
            anns_field="vector",
            limit=max(len(self.chunks), 1),
            output_fields=["chunk_id"],
        )
        scores: Dict[str, float] = {}
        for hit in results[0] if results else []:
            entity = hit.get("entity", {}) if isinstance(hit, dict) else getattr(hit, "entity", {})
            chunk_id = entity.get("chunk_id") if isinstance(entity, dict) else None
            distance = hit.get("distance", 0.0) if isinstance(hit, dict) else getattr(hit, "distance", 0.0)
            if chunk_id:
                scores[chunk_id] = max(0.0, float(distance))
        return scores

    def _connect(self):
        try:
            from pymilvus import MilvusClient
        except Exception as exc:  # pragma: no cover - optional dependency.
            raise RuntimeError("pymilvus is not installed") from exc

        uri = os.getenv("MILVUS_URI", "http://localhost:19530")
        token = os.getenv("MILVUS_TOKEN") or None
        return MilvusClient(uri=uri, token=token)

    def _ensure_collection(self) -> None:
        if self.client.has_collection(self.collection):
            return
        self.client.create_collection(
            collection_name=self.collection,
            dimension=self.dim,
            metric_type="COSINE",
            consistency_level="Strong",
        )

    def upsert_chunks(self) -> int:
        data = [
            {
                "id": int(hashlib.md5(chunk.chunk_id.encode("utf-8")).hexdigest()[:15], 16),
                "chunk_id": chunk.chunk_id,
                "vector": _hash_embedding(chunk.tokens, self.dim),
            }
            for chunk in self.chunks
        ]
        if data:
            self.client.upsert(collection_name=self.collection, data=data)
        return len(data)


def _chunks_signature(chunks: List[KnowledgeChunk]) -> str:
    digest = hashlib.md5()
    for chunk in chunks:
        digest.update(chunk.chunk_id.encode("utf-8"))
        digest.update(str(len(chunk.text)).encode("utf-8"))
    return digest.hexdigest()


def _vector_store_cache_key(backend: str, chunks: List[KnowledgeChunk]) -> str:
    if backend == "milvus":
        collection = os.getenv("MILVUS_COLLECTION", "skinscope_knowledge")
        uri = os.getenv("MILVUS_URI", "http://localhost:19530")
        return f"milvus:{uri}:{collection}:{_embedding_dim()}:{_chunks_signature(chunks)}"
    return f"local:{_chunks_signature(chunks)}"


def _get_vector_store(chunks: List[KnowledgeChunk], backend: str):
    key = _vector_store_cache_key(backend, chunks)
    if key in _vector_store_cache:
        return _vector_store_cache[key]
    if backend == "milvus":
        store = MilvusVectorStore(chunks, auto_upsert=False)
    else:
        store = LocalVectorStore(chunks)
    _vector_store_cache[key] = store
    return store


def ingest_knowledge_to_milvus(knowledge_type: str = "all") -> Dict[str, object]:
    """Offline ingestion entry point: chunk knowledge and upsert vectors to Milvus.

    Online retrieval should call Milvus search only. This ingestion function is
    intended for document upload/update jobs or a manual maintenance command.
    """
    chunks = build_index(knowledge_type)
    store = MilvusVectorStore(chunks, auto_upsert=False)
    upserted = store.upsert_chunks()
    _vector_store_cache[_vector_store_cache_key("milvus", chunks)] = store
    return {
        "knowledge_type": knowledge_type,
        "collection": store.collection,
        "vector_dim": store.dim,
        "chunk_count": len(chunks),
        "upserted": upserted,
    }


def _vector_scores(chunks: List[KnowledgeChunk], query_tokens: List[str]) -> tuple[Dict[str, float], str]:
    backend = os.getenv("RAG_VECTOR_BACKEND", "local").lower().strip()
    require_milvus = os.getenv("RAG_REQUIRE_MILVUS", "false").lower() == "true"
    if backend == "milvus":
        try:
            return _get_vector_store(chunks, "milvus").search(query_tokens), "milvus"
        except Exception as exc:
            if require_milvus:
                raise
            logger.warning(f"Milvus vector backend unavailable, fallback to local vector store: {exc}")
    return _get_vector_store(chunks, "local").search(query_tokens), "local"


def _retrieval_mode() -> str:
    mode = os.getenv("RETRIEVAL_MODE", "hybrid").lower().strip()
    if mode not in {"bm25", "vector", "hybrid"}:
        logger.warning(f"未知 RETRIEVAL_MODE={mode}, 使用 hybrid")
        return "hybrid"
    return mode


def _rerank_enabled() -> bool:
    return os.getenv("RAG_ENABLE_RERANK", "true").lower() == "true"


def _recall_top_k(top_k: int) -> int:
    configured = int(os.getenv("RAG_RECALL_TOP_K", "20"))
    return max(top_k, configured)


def _bm25_scores(chunks: List[KnowledgeChunk], query_tokens: List[str]) -> Dict[str, float]:
    query_counter = Counter(query_tokens)
    doc_freq = Counter()
    for chunk in chunks:
        doc_freq.update(set(chunk.tokens))

    avg_len = sum(len(c.tokens) for c in chunks) / max(len(chunks), 1)
    k1 = 1.5
    b = 0.75
    scores = {}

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
        text = chunk.text.lower()
        phrase_boost = sum(
            6.0
            for token in set(query_tokens)
            if len(token) >= 2 and token not in GENERIC_QUERY_TERMS and token in text
        )
        score += phrase_boost
        if score > 0:
            scores[chunk.chunk_id] = score
    return scores


def _normalize(scores: Dict[str, float]) -> Dict[str, float]:
    if not scores:
        return {}
    max_score = max(scores.values())
    if max_score <= 0:
        return {}
    return {key: value / max_score for key, value in scores.items()}


def _rerank_score(
    query: str,
    query_tokens: List[str],
    chunk: KnowledgeChunk,
    bm25_norm: Dict[str, float],
    vector_scores: Dict[str, float],
) -> float:
    """Local demo reranker for candidate precision.

    Production can replace this deterministic scorer with a cross-encoder or
    hosted rerank API. The important architecture is recall first, rerank second.
    """
    meaningful_tokens = [
        token
        for token in dict.fromkeys(query_tokens)
        if len(token) >= 2 and token not in GENERIC_QUERY_TERMS
    ]
    chunk_token_set = set(chunk.tokens)
    if meaningful_tokens:
        matched = [token for token in meaningful_tokens if token in chunk_token_set or token in chunk.text.lower()]
        coverage = len(matched) / len(meaningful_tokens)
    else:
        matched = []
        coverage = 0.0

    lowered_chunk = chunk.text.lower()
    lowered_query = query.lower()
    phrase_hits = sum(1 for token in meaningful_tokens if token in lowered_chunk)
    exact_query_hit = 1.0 if len(lowered_query) >= 4 and lowered_query in lowered_chunk else 0.0
    phrase_score = min(1.0, phrase_hits / max(len(meaningful_tokens), 1) + exact_query_hit)
    lexical_density = len(matched) / max(len(set(chunk.tokens)), 1)

    return (
        0.40 * coverage
        + 0.25 * phrase_score
        + 0.15 * min(1.0, lexical_density * 8)
        + 0.10 * bm25_norm.get(chunk.chunk_id, 0.0)
        + 0.10 * vector_scores.get(chunk.chunk_id, 0.0)
    )


def retrieve_knowledge_detailed(query: str, knowledge_type: str = "all", top_k: int = 4) -> RetrievalResult:
    chunks = build_index(knowledge_type)
    mode = _retrieval_mode()
    if not chunks:
        return RetrievalResult(query, knowledge_type, top_k, 0.0, [], mode)

    query_tokens = _expand_query_tokens(query, _tokenize(query))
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
        return RetrievalResult(query, knowledge_type, top_k, 0.0, selected, mode)

    bm25_scores = _bm25_scores(chunks, query_tokens)
    bm25_norm = _normalize(bm25_scores)
    vector_scores, vector_backend = _vector_scores(chunks, query_tokens)
    rerank_enabled = mode == "hybrid" and _rerank_enabled()
    recall_top_k = _recall_top_k(top_k)

    if mode == "bm25":
        combined_scores = bm25_scores
        confidence_scale = 8.0
    elif mode == "vector":
        combined_scores = vector_scores
        confidence_scale = 1.0
    else:
        combined_scores = {}
        for chunk in chunks:
            combined_scores[chunk.chunk_id] = (
                0.65 * bm25_norm.get(chunk.chunk_id, 0.0)
                + 0.35 * vector_scores.get(chunk.chunk_id, 0.0)
            )
        combined_scores = {key: value for key, value in combined_scores.items() if value > 0}
        confidence_scale = 1.0

    chunk_by_id = {chunk.chunk_id: chunk for chunk in chunks}
    if rerank_enabled:
        bm25_candidates = sorted(bm25_scores.items(), key=lambda item: item[1], reverse=True)[:recall_top_k]
        vector_candidates = sorted(vector_scores.items(), key=lambda item: item[1], reverse=True)[:recall_top_k]
        candidate_ids = {
            chunk_id
            for chunk_id, _ in bm25_candidates + vector_candidates
            if chunk_id in chunk_by_id
        }
        scored = [
            (
                _rerank_score(query, query_tokens, chunk_by_id[chunk_id], bm25_norm, vector_scores),
                chunk_by_id[chunk_id],
            )
            for chunk_id in candidate_ids
        ]
        scored = [(score, chunk) for score, chunk in scored if score > 0]
        confidence_scale = 1.0
    else:
        scored = [
            (score, chunk_by_id[chunk_id])
            for chunk_id, score in combined_scores.items()
            if chunk_id in chunk_by_id
        ]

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
            score_details={
                "bm25": bm25_scores.get(chunk.chunk_id, 0.0),
                "bm25_norm": bm25_norm.get(chunk.chunk_id, 0.0),
                "vector": vector_scores.get(chunk.chunk_id, 0.0),
                "rerank": _rerank_score(query, query_tokens, chunk, bm25_norm, vector_scores)
                if rerank_enabled else 0.0,
                "final": float(score),
            },
        )
        for score, chunk in selected_pairs
    ]
    confidence = min(1.0, best_score / confidence_scale) if best_score > 0 else 0.0
    return RetrievalResult(
        query,
        knowledge_type,
        top_k,
        confidence,
        selected,
        mode,
        vector_backend,
        rerank_enabled,
        len(scored),
    )


def retrieve_knowledge(query: str, knowledge_type: str = "all", top_k: int = 4) -> str:
    return retrieve_knowledge_detailed(query, knowledge_type, top_k).to_prompt()


def clear_retriever_cache():
    _index_cache.clear()
    _vector_store_cache.clear()
