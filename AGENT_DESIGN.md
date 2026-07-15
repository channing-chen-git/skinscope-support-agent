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

## 诚实边界

当前是轻量 RAG，不是向量数据库 RAG；当前路由是规则优先，不是训练分类模型；当前 guardrail 是确定性规则，不是独立安全模型。
