# SkinScope Customer Support Agent

面向 SkinScope 皮肤检测设备售前/售后场景的本地化客服 Agent 系统。

## 项目定位

这是一个 **多意图路由 + 专家 Agent + 轻量 RAG + ResponseGuard + AgentTrace** 的客服 Agent 项目，适合投递 AI Agent、LLM 应用、RAG 客服、AI 业务支持相关岗位。

## 核心能力

- 多意图路由：产品咨询、售后问题、价格/账号/报告问题、投诉和人工接管。
- 专家 Agent：ProductAgent、ServiceAgent、DefaultAgent。
- 轻量 RAG：基于知识库 chunk 的 BM25-like 检索，返回 source、chunk_id、score、confidence。
- ResponseGuard：付款风险、医学越界、来源泄露、低置信度澄清和人工接管建议。
- AgentTrace：记录 trace_id、路由、检索、guardrail 和耗时指标。
- 多入口：FastAPI、Web 页面、SSE 流式响应、图像/语音接口预留、企业微信接入。
- 离线评测：不调用 LLM 也可以验证路由、检索和 guardrail。

## 架构

```text
User Message
    -> IntentRouter / route_verbose
    -> ProductAgent / ServiceAgent / DefaultAgent
    -> KnowledgeRetriever
    -> LLM Generation
    -> ResponseGuard
    -> AgentTrace
    -> API / Web / WeCom
```

## 运行

复制配置模板：

```bash
copy .env.example .env
```

安装依赖并启动：

```bash
pip install -r requirements.txt
python main.py
```

离线评测，不需要 LLM：

```bash
python tools/eval_retrieval.py
python tools/eval_agent_pipeline.py
```

## 开源安全

请不要提交以下内容：

- `.env`
- `data/`
- `logs/`
- `__pycache__/`
- 本地模型文件
- 真实用户对话数据

本仓库已提供 `.gitignore`，用于过滤本地运行文件、缓存文件和敏感配置。

## 简历写法

**SkinScope 本地化智能客服 Agent**  
技术栈：`FastAPI`, `Ollama/Qwen`, `RAG`, `SQLite`

- 设计多意图客服 Agent 系统，支持产品咨询、售后问题、默认接待和人工接管等不同链路，集成会话记忆、图像/语音入口和流式回复。
- 构建轻量 RAG 检索层，将产品/售后/账号/报告 FAQ 切分为知识块，基于 BM25-like 检索返回 `source`、`score`、`confidence`，降低全量知识注入带来的上下文浪费。
- 实现 ResponseGuard 与 Agent Trace，覆盖付款风险、医学越界、低置信度澄清、人工接管建议，并记录路由、检索、校验和耗时指标，支持离线评测和问题复盘。

## 诚实边界

当前是轻量 RAG，不是向量数据库；当前路由是规则优先，不是训练分类模型；当前 guardrail 是确定性规则，不是独立安全模型。这些设计保留了升级到 embedding retrieval、learned router 和 policy model 的接口空间。
