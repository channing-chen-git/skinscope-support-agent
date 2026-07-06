# Project Card: SkinScope Customer Support Agent

## One-liner

面向 SkinScope 皮肤检测设备的本地化客服 Agent，包含多意图路由、轻量 RAG、ResponseGuard 和 AgentTrace。

## Agent Capabilities

- IntentRouter：产品、售后、价格、投诉、人工接管等意图识别。
- Expert Agents：ProductAgent / ServiceAgent / DefaultAgent。
- KnowledgeRetriever：BM25-like chunk retrieval with source, score and confidence.
- ResponseGuard：付款风险、医学越界、低置信度澄清和人工接管。
- AgentTrace：记录路由、检索、guardrail 和耗时。
- Offline Eval：验证路由、检索和 guardrail，不依赖 LLM。

## Best Resume Angle

主打本地化 RAG 客服 Agent、可观测性和安全边界。适合 LLM 应用、客服 Agent、RAG 工程岗位。
