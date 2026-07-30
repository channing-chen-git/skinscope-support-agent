# SkinScope Customer Support Agent

面向 SkinScope 皮肤检测设备售前/售后场景的本地化客服 Agent 系统。

## 项目定位

这是一个 **LangGraph 工作流 + 多意图路由 + 专家 Agent + 轻量 RAG + ResponseGuard + AgentTrace** 的客服 Agent 项目。

## 核心能力

- Hybrid 意图路由：规则优先处理高频明确意图，低置信度或多意图冲突时调用 LLM ClassifyAgent 兜底。
- LangGraph 工作流：将 session 加载、意图识别、回复生成、人工接管策略、上下文持久化拆成显式节点。
- 多 Agent 协作：RouterAgent 负责意图路由，ProductAgent / ServiceAgent / DefaultAgent 负责领域回复，ResponseGuardAgent 负责安全检查，HumanHandoffAgent 负责人工接管。
- Anti-miss Hybrid RAG：query rewrite / multi-query 扩大召回，BM25 与 LocalVectorStore/Milvus 多路召回候选 chunk，再用 reranker 精排；切块保留章节标题与 overlap，最终只将 Top-K evidence 注入 Prompt。
- Context compression：长会话使用 rolling summary、structured_state 和 recent turns 组合上下文，控制 token 成本并保留关键客服事实。
- ResponseGuard：付款风险、医学越界、来源泄露、低置信度澄清和人工接管建议。
- AgentTrace：记录 trace_id、路由、检索、guardrail 和耗时指标。
- 多入口：FastAPI、Web 页面、SSE 流式响应、图像/语音接口预留、企业微信接入。
- 离线评测：不调用 LLM 也可以验证路由、检索和 guardrail。

## 架构

```text
User Message
    -> LangGraph: load_session
    -> LangGraph: route_intent
        -> manual_reply
        -> generate_reply
    -> LangGraph: apply_handoff_policy
    -> LangGraph: persist_context
    -> LangGraph: finalize
    -> API / Web / WeCom
```

其中 `generate_reply` 节点内部会调用专家 Agent，完成知识检索、LLM 生成与 ResponseGuard 安全约束。

多 Agent 协作链路：

```text
RouterAgent
    -> ProductAgent / ServiceAgent / DefaultAgent
    -> RAG Retriever: bm25 | vector | hybrid
        -> query rewrite / multi-query variants
        -> recall: BM25 Top-N + Vector Top-N
        -> rerank: precision ordering, with weighted hybrid fallback
        -> final Top-K evidence
    -> LLM response generation
    -> ResponseGuardAgent
    -> HumanHandoffAgent when risk or manual intent is detected
```

RAG 检索模式可通过环境变量切换：

```bash
RETRIEVAL_MODE=hybrid
TOP_K_RESULTS=3
RAG_RECALL_TOP_K=20
RAG_ENABLE_RERANK=true
RAG_ENABLE_MULTI_QUERY=true
RAG_MAX_QUERY_VARIANTS=4
RAG_CHUNK_MAX_CHARS=700
RAG_CHUNK_OVERLAP_CHARS=120
ENABLE_LLM_INTENT_ROUTER=true
RAG_VECTOR_BACKEND=local
# RAG_VECTOR_BACKEND=milvus
MILVUS_URI=http://localhost:19530
MILVUS_COLLECTION=skinscope_knowledge
```

`hybrid` 是默认模式：BM25 保证关键词命中，向量检索补充语义召回。`RAG_ENABLE_MULTI_QUERY=true` 时，系统会为用户问题生成多个确定性 query variants，覆盖同义表达、故障术语和领域词；`RAG_RECALL_TOP_K` 控制中间候选召回数量，`TOP_K_RESULTS` 控制最终注入 Prompt 的 evidence 数量。默认开启本地 deterministic reranker；如果设置 `RAG_ENABLE_RERANK=false`，系统会回退到原 weighted hybrid 融合分数。默认 `RAG_VECTOR_BACKEND=local`，无需外部服务即可运行；设置 `RAG_VECTOR_BACKEND=milvus` 后，在线请求只连接 Milvus 做向量 search，不再在用户提问时重复 upsert 全量知识库。

Milvus 生产化链路拆成两个阶段：

```text
离线 ingestion：
文档上传/更新 -> 切块 -> embedding -> upsert 到 Milvus

在线问答：
用户提问 -> query rewrite/multi-query -> BM25/Vector recall -> rerank -> Top-K chunk -> Prompt 注入 -> LLM 回答
```

切块阶段会保留章节标题并添加 overlap，降低答案跨段落时被切断导致的漏召回风险。离线入库命令：

```bash
RAG_VECTOR_BACKEND=milvus python tools/ingest_milvus.py all
```

当前 demo 使用 deterministic hash embedding 保持本地可复现，生产环境可替换为 bge、text2vec 或 OpenAI embedding。

意图路由也采用 hybrid 设计：`IntentRouter` 先用关键词和正则处理人工、投诉、WiFi 故障、产品参数等高频明确问题；当规则没有命中、多个意图冲突或置信度不足时，再调用 `ClassifyAgent` 结合当前消息和历史上下文做 LLM 分类。这样兼顾低延迟、可解释性和复杂语义理解能力。

## 运行

### 本地虚拟环境

使用 `venv`：

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

或者使用 Conda：

```bash
conda env create -f environment.yml
conda activate skinscope-support-agent
```

复制配置模板：

```bash
copy .env.example .env
```

运行时文件默认写入用户本地目录，避免把数据库、trace 和日志提交进仓库。你也可以在 `.env` 中显式指定：

```bash
SKINSCOPE_RUNTIME_DIR=./runtime
DB_PATH=./runtime/chat_history.db
DATABASE_URL=sqlite:///./runtime/chat_history.db
AGENT_TRACE_DIR=./runtime/agent_traces
```

### 会话存储：SQLite 本地可跑，MySQL 生产可配

客服 Agent 需要保留多轮会话、人工接管状态和历史消息。项目默认使用 SQLite，方便本地 demo、GitHub CI 和离线评测快速运行；生产部署时可以通过 `DATABASE_URL` 切换到 MySQL：

```bash
DATABASE_URL=mysql+pymysql://user:password@localhost:3306/skinscope_agent
```

代码中的 `context/database.py` 封装了 SQLite/MySQL 的连接差异，`ChatContextManager`、健康检查、后台统计和对话挖掘工具都通过同一个数据库入口访问会话数据。

### 上下文压缩：summary + structured memory + recent turns

多轮客服会话不会把全部历史直接塞进 Prompt。`ChatContextManager` 会在会话超过阈值后维护 `session_memory`：

```text
长历史消息 -> rolling summary
关键业务事实 -> structured_state
最近对话 -> recent N messages

Prompt context = 历史摘要 + 结构化记忆 + 最近几轮原文 + RAG evidence
```

默认配置：

```bash
ENABLE_CONTEXT_COMPRESSION=true
CONTEXT_RECENT_MESSAGES=8
CONTEXT_COMPRESSION_TRIGGER_MESSAGES=12
CONTEXT_SUMMARY_MAX_CHARS=900
CONTEXT_MAX_CHARS=4000
ENABLE_STRUCTURED_MEMORY=true
```

结构化记忆会抽取设备连接、报告、账号、充电等问题类型，以及已尝试步骤、指示灯状态、网络提示、人工接管信号等字段。Trace 中会记录 `context` 元信息，便于确认本轮回答使用了滑动窗口、摘要和结构化状态，而不是简单截断全部历史。

安装依赖并启动：

```bash
pip install -r requirements.txt
python main.py
```

Docker：

```bash
docker build -t skinscope-support-agent .
docker run -p 8000:8000 --env-file .env skinscope-support-agent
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

## 诚实边界

当前 RAG 默认使用本地向量检索适配层，不依赖外部向量数据库服务；Milvus 后端已拆分离线 ingestion 和在线 search，但 demo embedding 仍是 deterministic hash embedding，生产环境应替换为真实 embedding 模型。会话存储默认 SQLite，生产可通过 `DATABASE_URL` 切换 MySQL。当前路由是规则优先，不是训练分类模型；当前 guardrail 是确定性规则，不是独立安全模型。编排层已升级为 LangGraph，后续可以继续扩展失败重试、人工审批节点和更复杂的多分支状态流。
