"""
Production-style trace objects for the SkinScope customer-service Agent.

The trace is intentionally lightweight and JSON-serializable so it can be
returned by APIs, saved for debugging, or used in offline evaluation.
"""

import json
import os
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import RUNTIME_DIR, _resolve_path

TRACE_DIR = Path(_resolve_path(os.getenv("AGENT_TRACE_DIR", str(Path(RUNTIME_DIR) / "agent_traces"))))


@dataclass
class AgentTrace:
    trace_id: str
    session_id: str
    user_id: str
    message: str
    started_at: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S"))
    intent: str = ""
    agent_name: str = ""
    route: Dict[str, Any] = field(default_factory=dict)
    context: Dict[str, Any] = field(default_factory=dict)
    retrieval: Dict[str, Any] = field(default_factory=dict)
    guardrail: Dict[str, Any] = field(default_factory=dict)
    latency_ms: Dict[str, int] = field(default_factory=dict)
    status: str = "running"

    @classmethod
    def create(cls, session_id: str, user_id: str, message: str) -> "AgentTrace":
        return cls(
            trace_id=str(uuid.uuid4()),
            session_id=session_id,
            user_id=user_id,
            message=message[:500],
        )

    def mark_route(self, intent: str, agent_name: str, route_meta: Optional[Dict[str, Any]] = None):
        self.intent = intent
        self.agent_name = agent_name
        self.route = route_meta or {}

    def mark_retrieval(self, retrieval_meta: Optional[Dict[str, Any]]):
        self.retrieval = retrieval_meta or {}

    def mark_context(self, context_meta: Optional[Dict[str, Any]]):
        self.context = context_meta or {}

    def mark_guardrail(self, guardrail_meta: Optional[Dict[str, Any]]):
        self.guardrail = guardrail_meta or {}

    def mark_latency(self, name: str, start_time: float, end_time: Optional[float] = None):
        end = end_time if end_time is not None else time.time()
        self.latency_ms[name] = int((end - start_time) * 1000)

    def finish(self, status: str = "success") -> Dict[str, Any]:
        self.status = status
        return asdict(self)

    def save(self) -> str:
        TRACE_DIR.mkdir(parents=True, exist_ok=True)
        path = TRACE_DIR / f"{self.trace_id}.json"
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")
        return str(path)
