"""
SkinScope 智能客服系统 - 对话上下文管理

参考 XianyuAutoAgent 的设计，使用 SQLite 存储对话历史
"""

import sqlite3
import os
import json
from datetime import datetime
from typing import List, Dict, Optional
try:
    from loguru import logger
except ImportError:
    import logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

from config import config


class ChatContextManager:
    """
    聊天上下文管理器

    负责存储和检索用户与客服之间的对话历史
    """

    def __init__(self, max_history: int = 50):
        self.max_history = max_history
        self.db_path = config.database.db_path
        self._init_db()

    def _init_db(self):
        """初始化数据库"""
        db_dir = os.path.dirname(self.db_path)
        if db_dir and not os.path.exists(db_dir):
            os.makedirs(db_dir)

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # 消息表
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            user_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            content_type TEXT DEFAULT 'text',
            metadata TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
        ''')

        # 会话表
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS sessions (
            session_id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            user_name TEXT,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            last_active DATETIME DEFAULT CURRENT_TIMESTAMP,
            status TEXT DEFAULT 'active',
            manual_mode INTEGER DEFAULT 0
        )
        ''')

        # 创建索引
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_session ON messages (session_id)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_user ON messages (user_id)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_timestamp ON messages (timestamp)')

        conn.commit()
        conn.close()
        logger.info(f"数据库初始化完成: {self.db_path}")

    def get_or_create_session(self, session_id: str, user_id: str, user_name: str = "") -> Dict:
        """获取或创建会话"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        try:
            cursor.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,))
            session = cursor.fetchone()

            if not session:
                cursor.execute(
                    "INSERT INTO sessions (session_id, user_id, user_name) VALUES (?, ?, ?)",
                    (session_id, user_id, user_name)
                )
                conn.commit()
                return {
                    "session_id": session_id,
                    "user_id": user_id,
                    "user_name": user_name,
                    "status": "active",
                    "manual_mode": False,
                }

            return {
                "session_id": session[0],
                "user_id": session[1],
                "user_name": session[2],
                "status": session[5],
                "manual_mode": bool(session[6]),
            }
        finally:
            conn.close()

    def add_message(
        self,
        session_id: str,
        user_id: str,
        role: str,
        content: str,
        content_type: str = "text",
        metadata: Optional[Dict] = None,
    ):
        """添加消息到历史"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        try:
            cursor.execute(
                """INSERT INTO messages (session_id, user_id, role, content, content_type, metadata)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (session_id, user_id, role, content, content_type,
                 json.dumps(metadata, ensure_ascii=False) if metadata else None)
            )

            # 更新会话活跃时间
            cursor.execute(
                "UPDATE sessions SET last_active = ? WHERE session_id = ?",
                (datetime.now().isoformat(), session_id)
            )

            # 清理旧消息
            cursor.execute(
                """DELETE FROM messages WHERE session_id = ? AND id NOT IN
                   (SELECT id FROM messages WHERE session_id = ? ORDER BY timestamp DESC LIMIT ?)""",
                (session_id, session_id, self.max_history)
            )

            conn.commit()
        except Exception as e:
            logger.error(f"添加消息失败: {e}")
            conn.rollback()
        finally:
            conn.close()

    def get_context(self, session_id: str, limit: int = 20) -> str:
        """获取对话历史上下文"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        try:
            cursor.execute(
                """SELECT role, content FROM messages
                   WHERE session_id = ?
                   ORDER BY timestamp DESC LIMIT ?""",
                (session_id, limit)
            )

            messages = cursor.fetchall()
            messages.reverse()  # 按时间正序

            context_lines = []
            for role, content in messages:
                role_name = "用户" if role == "user" else "客服"
                context_lines.append(f"{role_name}: {content}")

            return "\n".join(context_lines)
        finally:
            conn.close()

    def get_context_messages(self, session_id: str, limit: int = 20) -> List[Dict]:
        """获取对话历史（消息格式）"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        try:
            cursor.execute(
                """SELECT role, content FROM messages
                   WHERE session_id = ?
                   ORDER BY timestamp DESC LIMIT ?""",
                (session_id, limit)
            )

            messages = cursor.fetchall()
            messages.reverse()

            return [{"role": role, "content": content} for role, content in messages]
        finally:
            conn.close()

    def set_manual_mode(self, session_id: str, manual: bool):
        """设置人工接管模式"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        try:
            cursor.execute(
                "UPDATE sessions SET manual_mode = ? WHERE session_id = ?",
                (1 if manual else 0, session_id)
            )
            conn.commit()
            logger.info(f"会话 {session_id} {'进入' if manual else '退出'}人工模式")
        finally:
            conn.close()

    def is_manual_mode(self, session_id: str) -> bool:
        """检查是否处于人工模式"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        try:
            cursor.execute("SELECT manual_mode FROM sessions WHERE session_id = ?", (session_id,))
            result = cursor.fetchone()
            return bool(result[0]) if result else False
        finally:
            conn.close()
