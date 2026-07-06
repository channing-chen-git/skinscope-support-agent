# SkinScope 本地化客服 Agent 增强说明

## 项目定位

面向 SkinScope 皮肤检测设备售前/售后场景的生产级客服 Agent。当前项目可以包装为：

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
- 新增 `AGENT_DESIGN.md`，用于简历包装和面试讲解。

## 简历包装建议

```text
SkinScope 本地化智能客服 Agent | FastAPI, Ollama/Qwen, RAG, SQLite
- 构建多意图客服 Agent 系统，支持产品咨询、售后问题、默认接待和人工接管等不同链路，集成会话记忆、图像/语音入口和流式回复。
- 设计轻量 RAG 检索层，将产品/售后/账号/报告 FAQ 切分为知识块，基于 BM25-like 检索返回 source、score、confidence，降低全量知识注入带来的上下文浪费。
- 实现 ResponseGuard 与 Agent Trace，覆盖付款风险、医学越界、低置信度澄清、人工接管建议，并记录路由、检索、校验和耗时指标，支持离线评测和问题复盘。
```

## 面试可讲问题

- 为什么客服 Agent 要拆成 IntentRouter、Expert Agent、Retriever、Guardrail？
- 为什么当前用 BM25-like 检索，而不是直接上向量数据库？
- 如何判断一次回答是否需要人工接管？
- Agent Trace 在排查线上回答错误时有什么用？
- 如果知识库扩大 100 倍，如何升级为 hybrid retrieval？

## 诚实边界

当前是轻量 RAG，不是向量数据库 RAG；当前路由是规则优先，不是训练分类模型；当前 guardrail 是确定性规则，不是独立安全模型。简历中可以说“具备可替换为 embedding retrieval / learned router / policy model 的架构”，不要说已经实现。
