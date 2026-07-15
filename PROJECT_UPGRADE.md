# SkinScope 本地化客服 Agent 增强说明

## 项目定位

面向 SkinScope 皮肤检测设备售前/售后场景的客服 Agent。当前项目的核心架构为：

> 多意图路由 + 专家 Agent + 轻量 RAG + Guardrail + Agent Trace 的本地化智能客服系统

## 已增强内容

- 新增 `agents/knowledge_retriever.py`，使用标准库实现 BM25-like 检索，不额外引入 FAISS/Chroma 依赖。
- 新增 `retrieve_knowledge_detailed()`，返回 source、chunk_id、score、confidence，用于 RAG 可解释性和 trace。
- `BaseAgent` 已改为按 Agent 类型检索相关知识，避免每次把全量知识库塞进 prompt。
- 新增 `agents/response_guard.py`，对付款风险、医学越界、来源泄露、低检索置信度和人工接管进行规则校验。
- 新增 `agents/agent_trace.py`，记录 trace_id、路由、检索、guardrail 和耗时指标。
- `service.py` 已接入 Agent Trace，普通聊天接口返回 `trace_id` 和 `agent_trace`。
- `/api/knowledge/refresh` 会同步清理知识缓存和检索索引缓存，支持知识库热更新。
- 新增 `tools/eval_retrieval.py`，可在不调用 LLM 的情况下评估知识召回效果。
- 新增 `tools/eval_agent_pipeline.py`，离线验证路由、检索和 guardrail，不依赖 LLM。
- 新增 `AGENT_DESIGN.md`，用于说明系统架构和核心链路。

## 诚实边界

当前是轻量 RAG，不是向量数据库 RAG；当前路由是规则优先，不是训练分类模型；当前 guardrail 是确定性规则，不是独立安全模型。
