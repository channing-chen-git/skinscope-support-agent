"""
LangGraph-style orchestration for the SkinScope support agent.

The project already had routing, retrieval, generation and guardrail modules.
This workflow makes those stages explicit as graph nodes so the runtime is
easier to explain, observe, and extend with branches such as human handoff.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional, TypedDict

try:
    from langgraph.graph import END, START, StateGraph

    LANGGRAPH_AVAILABLE = True
except Exception:  # pragma: no cover - exercised only when dependency is absent.
    END = "__end__"
    START = "__start__"
    StateGraph = None
    LANGGRAPH_AVAILABLE = False

from agents.agent_trace import AgentTrace


class WorkflowState(TypedDict, total=False):
    session_id: str
    user_id: str
    user_name: str
    message: str
    context_text: str
    context_meta: Dict[str, Any]
    session: Dict[str, Any]
    trace: AgentTrace
    route_result: Dict[str, Any]
    intent: str
    agent: Any
    reply: str
    is_manual_mode: bool
    route_started_at: float
    route_finished_at: float
    generate_finished_at: float
    trace_path: str
    agent_trace: Dict[str, Any]
    runtime: Dict[str, Any]
    status: str


class LocalCompiledGraph:
    """Fallback runtime used before langgraph is installed."""

    def __init__(self, owner: "SkinScopeSupportGraph"):
        self.owner = owner

    def invoke(self, state: WorkflowState) -> WorkflowState:
        current = self.owner._load_session(state)
        branch = self.owner._after_load(current)
        if branch == "manual_reply":
            current = self.owner._manual_reply(current)
        else:
            current = self.owner._route_intent(current)
            branch = self.owner._after_route(current)
            if branch == "manual_reply":
                current = self.owner._manual_reply(current)
            else:
                current = self.owner._generate_reply(current)
                current = self.owner._apply_handoff_policy(current)
        current = self.owner._persist_context(current)
        current = self.owner._finalize(current)
        return current


class SkinScopeSupportGraph:
    """Graph runtime that models route, answer, guard, handoff, and persistence."""

    def __init__(self, intent_router, context_manager):
        self.intent_router = intent_router
        self.context_manager = context_manager
        self.graph = self._build_graph()

    def invoke(
        self,
        session_id: str,
        user_id: str,
        user_name: str,
        message: str,
    ) -> Dict[str, Any]:
        final_state = self.graph.invoke(
            {
                "session_id": session_id,
                "user_id": user_id,
                "user_name": user_name,
                "message": message,
            }
        )
        return {
            "reply": final_state["reply"],
            "intent": final_state["intent"],
            "is_manual_mode": final_state["is_manual_mode"],
            "trace_id": final_state["trace"].trace_id,
            "trace_path": final_state["trace_path"],
            "agent_trace": final_state["agent_trace"],
            "runtime": final_state.get("runtime", {}),
        }

    def runtime_info(self) -> Dict[str, Any]:
        return {
            "framework": "langgraph" if LANGGRAPH_AVAILABLE else "langgraph-compatible-fallback",
            "agent_roles": [
                {
                    "name": "RouterAgent",
                    "responsibility": "Classify intent and select the next specialist agent.",
                },
                {
                    "name": "ProductAgent",
                    "responsibility": "Answer product capability and device-parameter questions with RAG evidence.",
                },
                {
                    "name": "ServiceAgent",
                    "responsibility": "Handle after-sales troubleshooting and account/report issues with RAG evidence.",
                },
                {
                    "name": "DefaultAgent",
                    "responsibility": "Handle greetings, unclear requests and fallback replies.",
                },
                {
                    "name": "ResponseGuardAgent",
                    "responsibility": "Inspect medical, payment, leakage and low-confidence risks.",
                },
                {
                    "name": "HumanHandoffAgent",
                    "responsibility": "Route complaints, manual-service requests and risky conversations to manual mode.",
                },
            ],
            "graph_nodes": [
                "load_session",
                "route_intent",
                "manual_reply",
                "generate_reply",
                "apply_handoff_policy",
                "persist_context",
                "finalize",
            ],
        }

    def _build_graph(self):
        if StateGraph is None:
            return LocalCompiledGraph(self)

        graph = StateGraph(WorkflowState)
        graph.add_node("load_session", self._load_session)
        graph.add_node("route_intent", self._route_intent)
        graph.add_node("manual_reply", self._manual_reply)
        graph.add_node("generate_reply", self._generate_reply)
        graph.add_node("apply_handoff_policy", self._apply_handoff_policy)
        graph.add_node("persist_context", self._persist_context)
        graph.add_node("finalize", self._finalize)

        graph.add_edge(START, "load_session")
        graph.add_conditional_edges(
            "load_session",
            self._after_load,
            {
                "manual_reply": "manual_reply",
                "route_intent": "route_intent",
            },
        )
        graph.add_conditional_edges(
            "route_intent",
            self._after_route,
            {
                "manual_reply": "manual_reply",
                "generate_reply": "generate_reply",
            },
        )
        graph.add_edge("generate_reply", "apply_handoff_policy")
        graph.add_edge("apply_handoff_policy", "persist_context")
        graph.add_edge("manual_reply", "persist_context")
        graph.add_edge("persist_context", "finalize")
        graph.add_edge("finalize", END)
        return graph.compile()

    def _load_session(self, state: WorkflowState) -> WorkflowState:
        started_at = time.time()
        trace = AgentTrace.create(
            session_id=state["session_id"],
            user_id=state["user_id"],
            message=state["message"],
        )
        session = self.context_manager.get_or_create_session(
            session_id=state["session_id"],
            user_id=state["user_id"],
            user_name=state["user_name"],
        )
        context_text = self.context_manager.get_context(state["session_id"])
        context_meta = {}
        if hasattr(self.context_manager, "get_context_metadata"):
            context_meta = self.context_manager.get_context_metadata(state["session_id"])
        trace.mark_context(context_meta)
        return {
            **state,
            "trace": trace,
            "session": session,
            "context_text": context_text,
            "context_meta": context_meta,
            "route_started_at": started_at,
        }

    def _after_load(self, state: WorkflowState) -> str:
        if state["session"].get("manual_mode"):
            return "manual_reply"
        return "route_intent"

    def _route_intent(self, state: WorkflowState) -> WorkflowState:
        route_result = self.intent_router.route_verbose(state["message"], state.get("context_text", ""))
        trace: AgentTrace = state["trace"]
        trace.mark_route(route_result["intent"], route_result["agent_name"], route_result["route_meta"])
        route_finished_at = time.time()
        return {
            **state,
            "route_result": route_result,
            "intent": route_result["intent"],
            "agent": route_result["agent"],
            "route_finished_at": route_finished_at,
            "runtime": {
                **self.runtime_info(),
                "route_strategy": route_result["route_meta"].get("strategy"),
                "context": state.get("context_meta", {}),
            },
        }

    def _after_route(self, state: WorkflowState) -> str:
        if self.intent_router.is_manual_intent(state["intent"]):
            return "manual_reply"
        return "generate_reply"

    def _manual_reply(self, state: WorkflowState) -> WorkflowState:
        trace: AgentTrace = state["trace"]
        if not state.get("intent"):
            trace.mark_route("manual", "ManualHandoff", {"strategy": "session_manual_mode"})
        reply = self.intent_router.get_manual_reply()
        return {
            **state,
            "intent": state.get("intent", "manual"),
            "reply": f"[人工服务中] {reply}" if state["session"].get("manual_mode") else reply,
            "is_manual_mode": True,
            "status": "manual",
            "runtime": {
                **state.get("runtime", {}),
                **self.runtime_info(),
                "manual_handoff": True,
            },
        }

    def _generate_reply(self, state: WorkflowState) -> WorkflowState:
        agent = state["agent"]
        reply = agent.generate(
            user_msg=state["message"],
            context=state.get("context_text", ""),
        )
        runtime_meta = agent.get_runtime_metadata()
        trace: AgentTrace = state["trace"]
        trace.mark_retrieval(runtime_meta.get("retrieval"))
        trace.mark_guardrail(runtime_meta.get("guardrail"))
        generate_finished_at = time.time()
        return {
            **state,
            "reply": reply,
            "is_manual_mode": False,
            "generate_finished_at": generate_finished_at,
            "runtime": {
                **state.get("runtime", {}),
                "agent_runtime": runtime_meta,
            },
            "status": "success",
        }

    def _apply_handoff_policy(self, state: WorkflowState) -> WorkflowState:
        guardrail = state.get("runtime", {}).get("agent_runtime", {}).get("guardrail", {}) or {}
        action = guardrail.get("action")
        if action != "handoff":
            return state

        reply = (
            f"{state['reply']}\n\n如需进一步处理，我已建议转人工。"
            f"{self.intent_router.get_manual_reply()}"
        )
        return {
            **state,
            "reply": reply,
            "is_manual_mode": True,
            "status": "handoff",
        }

    def _persist_context(self, state: WorkflowState) -> WorkflowState:
        session_id = state["session_id"]
        user_id = state["user_id"]
        self.context_manager.add_message(session_id, user_id, "user", state["message"])
        self.context_manager.add_message(session_id, "system", "assistant", state["reply"])

        trace: AgentTrace = state["trace"]
        route_finished_at = state.get("route_finished_at", state.get("route_started_at"))
        generate_finished_at = state.get("generate_finished_at", route_finished_at)
        route_started_at = state.get("route_started_at", generate_finished_at)
        if route_finished_at is not None:
            trace.mark_latency("route", route_started_at, route_finished_at)
        if generate_finished_at is not None and route_finished_at is not None:
            trace.mark_latency("generate", route_finished_at, generate_finished_at)
        trace.mark_latency("total", route_started_at, time.time())
        return state

    def _finalize(self, state: WorkflowState) -> WorkflowState:
        trace: AgentTrace = state["trace"]
        status = state.get("status", "success")
        agent_trace = trace.finish(status)
        trace_path = trace.save()
        return {
            **state,
            "trace_path": trace_path,
            "agent_trace": agent_trace,
        }
