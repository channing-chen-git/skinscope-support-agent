# SkinScope Customer Support Agent

面向 SkinScope 皮肤检测设备售前/售后场景的本地化客服 Agent 系统。

## 项目定位

这是一个 **LangGraph 工作流 + 多意图路由 + 专家 Agent + 轻量 RAG + ResponseGuard + AgentTrace** 的客服 Agent 项目。

## 核心能力

- 多意图路由：产品咨询、售后问题、价格/账号/报告问题、投诉和人工接管。
- LangGraph 工作流：将 session 加载、意图识别、回复生成、人工接管策略、上下文持久化拆成显式节点。
- 专家 Agent：ProductAgent、ServiceAgent、DefaultAgent。
- 轻量 RAG：基于知识库 chunk 的 BM25-like 检索，返回 source、chunk_id、score、confidence。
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
AGENT_TRACE_DIR=./runtime/agent_traces
```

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

当前是轻量 RAG，不是向量数据库；当前路由是规则优先，不是训练分类模型；当前 guardrail 是确定性规则，不是独立安全模型。编排层已升级为 LangGraph，后续可以继续扩展失败重试、人工审批节点和更复杂的多分支状态流。
