"""
SkinScope 智能客服系统 - 对话上下文管理

参考 XianyuAutoAgent 的设计，使用可配置数据库存储对话历史
"""

import json
from datetime import datetime
from typing import List, Dict, Optional
try:
    from loguru import logger
except ImportError:
    import logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

from context.database import db


class ChatContextManager:
    """
    聊天上下文管理器

    负责存储和检索用户与客服之间的对话历史
    """

    def __init__(self, max_history: int = 50):
        self.max_history = max_history
        self._init_db()

    def _init_db(self):
        """初始化数据库"""
        with db.connection() as conn:
            cursor = conn.cursor()

            if db.backend == "mysql":
                cursor.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTO_INCREMENT,
                    session_id VARCHAR(128) NOT NULL,
                    user_id VARCHAR(128) NOT NULL,
                    role VARCHAR(32) NOT NULL,
                    content TEXT NOT NULL,
                    content_type VARCHAR(32) DEFAULT 'text',
                    metadata TEXT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    INDEX idx_session (session_id),
                    INDEX idx_user (user_id),
                    INDEX idx_timestamp (timestamp)
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
                """)
                cursor.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id VARCHAR(128) PRIMARY KEY,
                    user_id VARCHAR(128) NOT NULL,
                    user_name VARCHAR(255),
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                    last_active DATETIME DEFAULT CURRENT_TIMESTAMP,
                    status VARCHAR(32) DEFAULT 'active',
                    manual_mode TINYINT DEFAULT 0
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
                """)
            else:
                cursor.execute("""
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
                """)
                cursor.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    user_name TEXT,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                    last_active DATETIME DEFAULT CURRENT_TIMESTAMP,
                    status TEXT DEFAULT 'active',
                    manual_mode INTEGER DEFAULT 0
                )
                """)
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_session ON messages (session_id)")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_user ON messages (user_id)")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_timestamp ON messages (timestamp)")

            conn.commit()
        logger.info(f"数据库初始化完成: {db.describe()}")

    @staticmethod
    def _now() -> str:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def get_or_create_session(self, session_id: str, user_id: str, user_name: str = "") -> Dict:
        """获取或创建会话"""
        with db.connection() as conn:
            cursor = conn.cursor()
            db.execute(cursor, "SELECT * FROM sessions WHERE session_id = ?", (session_id,))
            session = cursor.fetchone()

            if not session:
                db.execute(
                    cursor,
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
        with db.connection() as conn:
            cursor = conn.cursor()
            try:
                db.execute(
                    cursor,
                """INSERT INTO messages (session_id, user_id, role, content, content_type, metadata)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                    (session_id, user_id, role, content, content_type,
                     json.dumps(metadata, ensure_ascii=False) if metadata else None)
                )

                # 更新会话活跃时间
                db.execute(
                    cursor,
                    "UPDATE sessions SET last_active = ? WHERE session_id = ?",
                    (self._now(), session_id)
                )

                # 清理旧消息：先查保留 ID，再删除其他记录，兼容 SQLite/MySQL。
                db.execute(
                    cursor,
                    """SELECT id FROM messages
                       WHERE session_id = ?
                       ORDER BY timestamp DESC, id DESC LIMIT ?""",
                    (session_id, self.max_history)
                )
                keep_ids = [row[0] for row in cursor.fetchall()]
                if keep_ids:
                    placeholders = ", ".join(["?"] * len(keep_ids))
                    db.execute(
                        cursor,
                        f"DELETE FROM messages WHERE session_id = ? AND id NOT IN ({placeholders})",
                        (session_id, *keep_ids)
                    )

                conn.commit()
            except Exception as e:
                logger.error(f"添加消息失败: {e}")
                conn.rollback()

    def get_context(self, session_id: str, limit: int = 20) -> str:
        """获取对话历史上下文"""
        with db.connection() as conn:
            cursor = conn.cursor()
            db.execute(
                cursor,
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

    def get_context_messages(self, session_id: str, limit: int = 20) -> List[Dict]:
        """获取对话历史（消息格式）"""
        with db.connection() as conn:
            cursor = conn.cursor()
            db.execute(
                cursor,
                """SELECT role, content FROM messages
                   WHERE session_id = ?
                   ORDER BY timestamp DESC LIMIT ?""",
                (session_id, limit)
            )

            messages = cursor.fetchall()
            messages.reverse()

            return [{"role": role, "content": content} for role, content in messages]

    def set_manual_mode(self, session_id: str, manual: bool):
        """设置人工接管模式"""
        with db.connection() as conn:
            cursor = conn.cursor()
            db.execute(
                cursor,
                "UPDATE sessions SET manual_mode = ? WHERE session_id = ?",
                (1 if manual else 0, session_id)
            )
            conn.commit()
            logger.info(f"会话 {session_id} {'进入' if manual else '退出'}人工模式")

    def is_manual_mode(self, session_id: str) -> bool:
        """检查是否处于人工模式"""
        with db.connection() as conn:
            cursor = conn.cursor()
            db.execute(cursor, "SELECT manual_mode FROM sessions WHERE session_id = ?", (session_id,))
            result = cursor.fetchone()
            return bool(result[0]) if result else False
