"""
SkinScope 智能客服系统 - 配置管理
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional
try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*args, **kwargs):
        return False

# 加载环境变量
load_dotenv()

BASE_DIR = Path(__file__).parent


def _default_runtime_dir() -> Path:
    """Return a user-writable runtime directory for databases, logs and traces."""
    if os.getenv("SKINSCOPE_RUNTIME_DIR"):
        return Path(os.getenv("SKINSCOPE_RUNTIME_DIR")).expanduser()
    if os.name == "nt" and os.getenv("LOCALAPPDATA"):
        return Path(os.getenv("LOCALAPPDATA")) / "skinscope-support-agent"
    return Path.home() / ".skinscope-support-agent"


def _resolve_path(value: str) -> str:
    path = Path(value).expanduser()
    if path.is_absolute():
        return str(path)
    return str((BASE_DIR / path).resolve())


RUNTIME_DIR = _default_runtime_dir()


@dataclass
class LLMConfig:
    """LLM 模型配置 - 使用 Qwen3.5 官方推荐参数"""
    model_path: str = os.getenv("LLM_MODEL_PATH", str(BASE_DIR / "models" / "Qwen3.5-2B-Q4_K_M.gguf"))
    api_base: str = os.getenv("LLM_API_BASE", "http://localhost:8000/v1")
    api_key: str = os.getenv("LLM_API_KEY", "EMPTY")
    model_name: str = os.getenv("LLM_MODEL_NAME", "Qwen3.5-2B")
    require_api: bool = os.getenv("REQUIRE_LLM", "true").lower() == "true"

    # 采样参数（官方推荐：文本任务非思考模式）
    max_tokens: int = int(os.getenv("LLM_MAX_TOKENS", "4096"))
    temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.7"))
    top_p: float = float(os.getenv("LLM_TOP_P", "1.0"))
    top_k: int = int(os.getenv("LLM_TOP_K", "20"))
    presence_penalty: float = float(os.getenv("LLM_PRESENCE_PENALTY", "1.0"))
    repeat_penalty: float = float(os.getenv("LLM_REPEAT_PENALTY", "1.0"))

    # 思考模式
    enable_thinking: bool = os.getenv("LLM_ENABLE_THINKING", "false").lower() == "true"
    timeout: float = float(os.getenv("LLM_TIMEOUT", "60"))
    retries: int = int(os.getenv("LLM_RETRIES", "2"))


@dataclass
class EmbeddingConfig:
    """Embedding 模型配置"""
    model_path: str = os.getenv("EMBEDDING_MODEL_PATH", str(BASE_DIR / "models" / "text2vec-base-chinese"))
    dimension: int = int(os.getenv("EMBEDDING_DIM", "768"))


@dataclass
class VisionConfig:
    """Vision 模型配置"""
    model_path: str = os.getenv("VISION_MODEL_PATH", "")
    api_base: str = os.getenv("VISION_API_BASE", "http://localhost:11434/v1")
    model_name: str = os.getenv("VISION_MODEL_NAME", "")  # 视觉模型名称，为空则使用 LLM_MODEL_NAME
    enabled: bool = os.getenv("ENABLE_IMAGE_PROCESSING", "true").lower() == "true"

    def get_model_name(self, default_model: str) -> str:
        """获取视觉模型名称，如果未配置则使用默认模型"""
        return self.model_name if self.model_name else default_model


@dataclass
class DatabaseConfig:
    """数据库配置"""
    db_path: str = _resolve_path(os.getenv("DB_PATH", str(RUNTIME_DIR / "chat_history.db")))
    database_url: str = os.getenv("DATABASE_URL", f"sqlite:///{db_path.replace(os.sep, '/')}")
    chroma_path: str = _resolve_path(os.getenv("CHROMA_PATH", str(RUNTIME_DIR / "chroma_db")))


@dataclass
class KnowledgeConfig:
    """知识库配置"""
    knowledge_dir: str = os.getenv("KNOWLEDGE_DIR", str(BASE_DIR / "knowledge"))
    max_context_length: int = int(os.getenv("MAX_CONTEXT_LENGTH", "4096"))
    top_k: int = int(os.getenv("TOP_K_RESULTS", "3"))
    recall_top_k: int = int(os.getenv("RAG_RECALL_TOP_K", "20"))
    enable_multi_query: bool = os.getenv("RAG_ENABLE_MULTI_QUERY", "true").lower() == "true"
    max_query_variants: int = int(os.getenv("RAG_MAX_QUERY_VARIANTS", "4"))
    chunk_max_chars: int = int(os.getenv("RAG_CHUNK_MAX_CHARS", "700"))
    chunk_overlap_chars: int = int(os.getenv("RAG_CHUNK_OVERLAP_CHARS", "120"))
    retrieval_mode: str = os.getenv("RETRIEVAL_MODE", "hybrid")
    enable_rerank: bool = os.getenv("RAG_ENABLE_RERANK", "true").lower() == "true"
    enabled: bool = os.getenv("ENABLE_RAG", "true").lower() == "true"


@dataclass
class ContextConfig:
    """多轮对话上下文压缩配置"""
    enable_compression: bool = os.getenv("ENABLE_CONTEXT_COMPRESSION", "true").lower() == "true"
    recent_messages: int = int(os.getenv("CONTEXT_RECENT_MESSAGES", "8"))
    compression_trigger_messages: int = int(os.getenv("CONTEXT_COMPRESSION_TRIGGER_MESSAGES", "12"))
    summary_max_chars: int = int(os.getenv("CONTEXT_SUMMARY_MAX_CHARS", "900"))
    max_context_chars: int = int(os.getenv("CONTEXT_MAX_CHARS", "4000"))
    enable_structured_memory: bool = os.getenv("ENABLE_STRUCTURED_MEMORY", "true").lower() == "true"


@dataclass
class ServerConfig:
    """服务器配置"""
    host: str = os.getenv("HOST", "0.0.0.0")
    port: int = int(os.getenv("PORT", "8080"))
    log_level: str = os.getenv("LOG_LEVEL", "INFO")


@dataclass
class WeComConfig:
    """企业微信配置"""
    bot_id: str = os.getenv("WECOM_BOT_ID", "")
    bot_secret: str = os.getenv("WECOM_BOT_SECRET", "")
    enabled: bool = os.getenv("WECOM_ENABLED", "true").lower() == "true"


@dataclass
class AppConfig:
    """应用总配置"""
    llm: LLMConfig = field(default_factory=LLMConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    knowledge: KnowledgeConfig = field(default_factory=KnowledgeConfig)
    context: ContextConfig = field(default_factory=ContextConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    wecom: WeComConfig = field(default_factory=WeComConfig)
    enable_manual_mode: bool = os.getenv("ENABLE_MANUAL_MODE", "true").lower() == "true"


# 全局配置实例
config = AppConfig()
