# SkinScope 客服 Agent 架构设计说明

## 项目定位

面向 SkinScope 皮肤检测设备售前/售后咨询的本地化客服 Agent 系统。系统包含意图路由、多专家 Agent、知识检索、会话记忆、多模态入口、人工接管、回答安全校验和 Agent Trace。

## 核心链路

```text
User Message
    -> IntentRouter: 规则路由并输出 route_meta
    -> Expert Agent: ProductAgent / ServiceAgent / DefaultAgent
    -> Knowledge Retriever: BM25-like chunk retrieval with source metadata
    -> LLM Generation: 注入会话上下文和相关知识片段
    -> ResponseGuard: 安全边界、低置信度澄清、人工接管建议
    -> AgentTrace: trace_id、路由、检索、guardrail、耗时
```

## 这次升级后的高级点

- 可解释路由：`route_verbose()` 返回匹配关键词、模式、策略和候选项。
- 可追踪 RAG：`retrieve_knowledge_detailed()` 返回 chunk_id、source、score、confidence。
- 回答 Guardrail：拦截付款风险、医学诊断/治疗越界、来源泄露，低检索置信度时引导用户补充信息。
- Agent Trace：每次普通聊天保存 JSON trace，记录路由、检索、生成、校验和耗时。
- 离线评测：`tools/eval_agent_pipeline.py` 不调用 LLM，验证路由、检索和 guardrail 的确定性质量。

## 简历标题建议

SkinScope 本地化智能客服 Agent：多意图路由 + RAG 检索 + Guardrail + Agent Trace 的生产级客服系统

## 简历 bullet 建议

```text
- 设计多 Agent 客服路由架构，将产品咨询、售后问题、默认接待和人工接管拆分为不同处理链路，支持会话记忆、图像/语音入口和流式回复。
- 构建轻量 RAG 检索层，基于知识库 chunk 进行 BM25-like 召回，返回 source、score、confidence 等 metadata，减少全量知识注入带来的上下文浪费和无关回答。
- 实现 ResponseGuard 与 Agent Trace，覆盖付款风险、医学越界、低置信度澄清和人工接管建议，并记录路由、检索、校验和耗时指标，支持离线评测和问题复盘。
```

## 诚实边界

当前是轻量 RAG，不是向量数据库 RAG；当前路由是规则优先，不是训练分类模型；当前 guardrail 是确定性规则，不是独立安全模型。简历中可以说“可替换为 embedding retrieval / learned router / policy model”，不要说已经实现。
