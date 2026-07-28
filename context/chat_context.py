"""
SkinScope 智能客服系统 - 对话上下文管理

参考 XianyuAutoAgent 的设计，使用可配置数据库存储对话历史
"""

import json
import re
from datetime import datetime
from typing import Any, List, Dict, Optional
try:
    from loguru import logger
except ImportError:
    import logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

from context.database import db
from config import config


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
                cursor.execute("""
                CREATE TABLE IF NOT EXISTS session_memory (
                    session_id VARCHAR(128) PRIMARY KEY,
                    summary TEXT,
                    structured_state TEXT,
                    summarized_until_id BIGINT DEFAULT 0,
                    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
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
                cursor.execute("""
                CREATE TABLE IF NOT EXISTS session_memory (
                    session_id TEXT PRIMARY KEY,
                    summary TEXT,
                    structured_state TEXT,
                    summarized_until_id INTEGER DEFAULT 0,
                    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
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

                self._maybe_compress_context(cursor, session_id)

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
            if config.context.enable_compression:
                return self._get_compressed_context(cursor, session_id, limit)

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

    def get_context_metadata(self, session_id: str) -> Dict[str, Any]:
        """Return compression metadata for AgentTrace and debugging."""
        with db.connection() as conn:
            cursor = conn.cursor()
            memory = self._get_memory(cursor, session_id)
            db.execute(cursor, "SELECT COUNT(*) FROM messages WHERE session_id = ?", (session_id,))
            message_count = cursor.fetchone()[0]
            return {
                "compression_enabled": config.context.enable_compression,
                "structured_memory_enabled": config.context.enable_structured_memory,
                "recent_messages": config.context.recent_messages,
                "compression_trigger_messages": config.context.compression_trigger_messages,
                "message_count": message_count,
                "has_summary": bool(memory["summary"]),
                "structured_state_keys": sorted(memory["structured_state"].keys()),
                "summarized_until_id": memory["summarized_until_id"],
            }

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

    def _get_compressed_context(self, cursor, session_id: str, limit: int = 20) -> str:
        memory = self._get_memory(cursor, session_id)
        recent_limit = min(limit, max(1, config.context.recent_messages))
        db.execute(
            cursor,
            """SELECT role, content FROM messages
               WHERE session_id = ?
               ORDER BY timestamp DESC, id DESC LIMIT ?""",
            (session_id, recent_limit)
        )
        messages = cursor.fetchall()
        messages.reverse()

        parts = []
        if memory["summary"]:
            parts.append(f"【历史摘要】\n{memory['summary']}")
        if config.context.enable_structured_memory and memory["structured_state"]:
            state_text = self._structured_state_to_text(memory["structured_state"])
            if state_text:
                parts.append(f"【结构化记忆】\n{state_text}")
        if messages:
            recent_lines = []
            for role, content in messages:
                role_name = "用户" if role == "user" else "客服"
                recent_lines.append(f"{role_name}: {content}")
            parts.append("【最近对话】\n" + "\n".join(recent_lines))

        context = "\n\n".join(parts)
        max_chars = max(1000, config.context.max_context_chars)
        if len(context) <= max_chars:
            return context
        return context[: max_chars // 2] + "\n...\n" + context[-max_chars // 2:]

    def _maybe_compress_context(self, cursor, session_id: str) -> None:
        if not config.context.enable_compression:
            return

        db.execute(
            cursor,
            """SELECT id, role, content FROM messages
               WHERE session_id = ?
               ORDER BY id ASC""",
            (session_id,)
        )
        rows = [
            {"id": row[0], "role": row[1], "content": row[2]}
            for row in cursor.fetchall()
        ]
        if len(rows) <= config.context.compression_trigger_messages:
            return

        recent_keep = max(1, config.context.recent_messages)
        memory = self._get_memory(cursor, session_id)
        compressible = [
            row for row in rows[:-recent_keep]
            if row["id"] > memory["summarized_until_id"]
        ]
        if not compressible:
            return

        summary = self._merge_summary(memory["summary"], compressible)
        structured_state = self._merge_structured_state(memory["structured_state"], compressible)
        summarized_until_id = compressible[-1]["id"]
        self._save_memory(cursor, session_id, summary, structured_state, summarized_until_id)

    def _get_memory(self, cursor, session_id: str) -> Dict[str, Any]:
        db.execute(
            cursor,
            """SELECT summary, structured_state, summarized_until_id
               FROM session_memory WHERE session_id = ?""",
            (session_id,)
        )
        row = cursor.fetchone()
        if not row:
            return {"summary": "", "structured_state": {}, "summarized_until_id": 0}
        try:
            structured_state = json.loads(row[1] or "{}")
        except json.JSONDecodeError:
            structured_state = {}
        return {
            "summary": row[0] or "",
            "structured_state": structured_state,
            "summarized_until_id": int(row[2] or 0),
        }

    def _save_memory(
        self,
        cursor,
        session_id: str,
        summary: str,
        structured_state: Dict[str, Any],
        summarized_until_id: int,
    ) -> None:
        payload = json.dumps(structured_state, ensure_ascii=False)
        if db.backend == "mysql":
            db.execute(
                cursor,
                """INSERT INTO session_memory
                   (session_id, summary, structured_state, summarized_until_id, updated_at)
                   VALUES (?, ?, ?, ?, ?)
                   ON DUPLICATE KEY UPDATE
                   summary = VALUES(summary),
                   structured_state = VALUES(structured_state),
                   summarized_until_id = VALUES(summarized_until_id),
                   updated_at = VALUES(updated_at)""",
                (session_id, summary, payload, summarized_until_id, self._now())
            )
        else:
            db.execute(
                cursor,
                """INSERT INTO session_memory
                   (session_id, summary, structured_state, summarized_until_id, updated_at)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(session_id) DO UPDATE SET
                   summary = excluded.summary,
                   structured_state = excluded.structured_state,
                   summarized_until_id = excluded.summarized_until_id,
                   updated_at = excluded.updated_at""",
                (session_id, summary, payload, summarized_until_id, self._now())
            )

    def _merge_summary(self, previous_summary: str, messages: List[Dict[str, Any]]) -> str:
        facts = []
        for row in messages:
            content = self._clean_text(row["content"])
            if not content:
                continue
            if row["role"] == "user":
                if any(word in content for word in ["失败", "打不开", "连不上", "怎么办", "投诉", "人工"]):
                    facts.append(f"用户提到：{content[:90]}")
            else:
                if any(word in content for word in ["检查", "重启", "确认", "联系", "转人工", "建议"]):
                    facts.append(f"客服建议：{content[:90]}")

        if not facts and messages:
            last_user = next((self._clean_text(row["content"]) for row in reversed(messages) if row["role"] == "user"), "")
            if last_user:
                facts.append(f"用户曾咨询：{last_user[:90]}")

        merged = "\n".join(part for part in [previous_summary, *facts] if part)
        max_chars = max(300, config.context.summary_max_chars)
        if len(merged) <= max_chars:
            return merged
        return "..." + merged[-max_chars:]

    def _merge_structured_state(
        self,
        previous_state: Dict[str, Any],
        messages: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        state = dict(previous_state or {})
        tried_steps = set(state.get("tried_steps", []))
        issues = set(state.get("issues", []))

        for row in messages:
            content = self._clean_text(row["content"])
            lowered = content.lower()
            if any(word in lowered for word in ["wifi", "wi-fi", "配网", "联网", "连不上"]):
                issues.add("设备 WiFi/配网问题")
            if any(word in content for word in ["报告", "评分", "档案"]):
                issues.add("报告查看/生成问题")
            if any(word in content for word in ["账号", "登录", "验证码"]):
                issues.add("账号登录问题")
            if any(word in content for word in ["充电", "续航", "电量"]):
                issues.add("充电/续航问题")
            if any(word in content for word in ["投诉", "人工", "真人"]):
                state["handoff_signal"] = True

            compact = content.replace(" ", "")
            compact_lower = compact.lower()
            if any(keyword in compact_lower for keyword in ["重启app", "重启应用"]):
                tried_steps.add("重启 App")
            if "蓝牙" in content and any(keyword in content for keyword in ["授权", "开", "开启"]):
                tried_steps.add("检查蓝牙授权")
            if "密码" in content or "wifi名称" in compact_lower or "wi-fi名称" in compact_lower:
                tried_steps.add("核对 WiFi 名称和密码")
            if any(keyword in content for keyword in ["清配网", "清除配网", "重新配网"]):
                tried_steps.add("清除配网并重新连接")
            if "本地网络权限" in content:
                tried_steps.add("检查本地网络权限")
            if any(keyword in content for keyword in ["联系技术", "远程语音", "视频协助"]):
                tried_steps.add("联系技术支持")

            if "快闪" in content:
                state["indicator_status"] = "快闪"
            elif "慢闪" in content:
                state["indicator_status"] = "慢闪"
            elif "常亮" in content:
                state["indicator_status"] = "常亮"
            if "2.4g" in lowered or "2.4G" in content:
                state["network_hint"] = "建议使用 2.4G 普通网络"
            elif "5g" in lowered or "5G" in content:
                state["network_hint"] = "可能涉及 5G WiFi 兼容问题"
            if any(word in content for word in ["还是不行", "仍未解决", "无效", "持续连接异常"]):
                state["unresolved"] = True

        if issues:
            state["issues"] = sorted(issues)
        if tried_steps:
            state["tried_steps"] = sorted(tried_steps)
        return state

    @staticmethod
    def _structured_state_to_text(state: Dict[str, Any]) -> str:
        labels = {
            "issues": "当前问题",
            "tried_steps": "已尝试步骤",
            "indicator_status": "指示灯状态",
            "network_hint": "网络提示",
            "unresolved": "是否未解决",
            "handoff_signal": "人工接管信号",
        }
        lines = []
        for key in ["issues", "tried_steps", "indicator_status", "network_hint", "unresolved", "handoff_signal"]:
            value = state.get(key)
            if value in (None, "", [], {}):
                continue
            if isinstance(value, list):
                value = "、".join(str(item) for item in value)
            elif isinstance(value, bool):
                value = "是" if value else "否"
            lines.append(f"- {labels[key]}：{value}")
        return "\n".join(lines)

    @staticmethod
    def _clean_text(text: str) -> str:
        text = re.sub(r"\s+", " ", text or "").strip()
        return text
