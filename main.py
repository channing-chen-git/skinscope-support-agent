"""
SkinScope 智能客服系统 - 主程序入口
"""

import sys
import uvicorn
from pathlib import Path
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from loguru import logger

from config import config
from api import router
from api.admin_routes import router as admin_router
from service import support_graph


# ============ 企微消息处理 ============

# handle_wecom_message 已废弃：企微机器人现在直接使用 service.py 的流式处理
# 见 wecom/bot.py 中的 _handle_text 方法


# ============ 日志配置 ============

logger.remove()
logger.add(
    sys.stderr,
    level=config.server.log_level,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
)

# ============ FastAPI 应用 ============

app = FastAPI(
    title="SkinScope 智能客服系统",
    description="基于 Qwen3.5-2B 的本地化智能客服",
    version="2.0.0",
)

# CORS 跨域支持
from fastapi.middleware.cors import CORSMiddleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 注册路由
app.include_router(router)       # 聊天接口
app.include_router(admin_router) # 管理后台

# 静态文件
web_dir = Path(__file__).parent / "web"
if web_dir.exists():
    app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")


@app.get("/")
async def index():
    """首页 - 用户聊天"""
    index_path = web_dir / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return {"message": "SkinScope 智能客服系统已启动", "docs": "/docs"}


@app.get("/admin")
async def admin():
    """管理后台"""
    admin_path = web_dir / "admin.html"
    if admin_path.exists():
        return FileResponse(str(admin_path))
    return {"error": "管理后台页面不存在"}


@app.on_event("startup")
async def startup():
    """启动时初始化"""
    logger.info("=" * 50)
    logger.info("SkinScope 智能客服系统启动中...")
    logger.info("=" * 50)
    logger.info(f"服务地址: http://{config.server.host}:{config.server.port}")
    logger.info(f"LLM 模型: {config.llm.model_name}")
    logger.info(f"知识注入: 启用（全量注入 system prompt）")
    logger.info(f"Agent 编排: {support_graph.runtime_info()['framework']}")
    logger.info(f"图像处理: {'启用' if config.vision.enabled else '禁用'}")

    # 检查语音识别
    try:
        from multimodal import get_voice_processor
        voice = get_voice_processor()
        voice_status = '就绪' if voice.is_ready else '未就绪(缺少模型)'
    except Exception:
        voice_status = '未安装(需要ffmpeg+onnxruntime)'
    logger.info(f"语音识别: {voice_status}")

    # 预加载知识库
    from agents.base_agent import get_all_knowledge
    knowledge = get_all_knowledge()
    logger.info(f"知识库: {len(knowledge)} 字符已加载")

    # 启动企微机器人
    try:
        from wecom import start_wecom_bot
        if start_wecom_bot():  # 企微 bot 内部直连 service 层流式处理
            logger.info("企业微信: 已连接")
        else:
            logger.info("企业微信: 未连接(检查SDK)")
    except Exception as e:
        logger.info(f"企业微信: 未启用({e})")

    logger.info("=" * 50)


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=config.server.host,
        port=config.server.port,
        reload=True,
        log_level=config.server.log_level.lower(),
    )
