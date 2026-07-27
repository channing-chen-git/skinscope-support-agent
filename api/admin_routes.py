"""
SkinScope 智能客服系统 - 管理后台 API

只保留管理独有功能：统计、用户管理、数据导出
聊天接口在 routes.py
"""

import csv
import io
import os
from datetime import datetime, timedelta
from typing import Optional, List
from fastapi import APIRouter, HTTPException, Query, Depends
from fastapi.security import APIKeyHeader
from fastapi.responses import Response
from pydantic import BaseModel
from loguru import logger

from context.database import db

router = APIRouter(prefix="/api/admin", tags=["管理后台"])

# API Key 鉴权
ADMIN_API_KEY = os.getenv("ADMIN_API_KEY", "skinscope-admin-dev")
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_admin_key(api_key: str = Depends(api_key_header)):
    """验证管理接口 API Key"""
    if not api_key or api_key != ADMIN_API_KEY:
        raise HTTPException(status_code=401, detail="无效的管理密钥")


# ============ 数据模型 ============

class StatsResponse(BaseModel):
    """统计响应"""
    total_sessions: int
    total_messages: int
    active_sessions: int
    top_questions: List[dict]


class UserInfo(BaseModel):
    """用户信息"""
    user_id: str
    user_name: str
    session_count: int
    last_active: str


# ============ 数据统计接口 ============

@router.get("/stats", response_model=StatsResponse)
async def get_stats(_=Depends(verify_admin_key)):
    """获取系统统计"""
    try:
        with db.connection() as conn:
            cursor = conn.cursor()

            cursor.execute("SELECT COUNT(*) FROM sessions")
            total_sessions = cursor.fetchone()[0]

            cursor.execute("SELECT COUNT(*) FROM messages")
            total_messages = cursor.fetchone()[0]

            active_threshold = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S")
            db.execute(
                cursor,
                "SELECT COUNT(*) FROM sessions WHERE last_active > ?",
                (active_threshold,),
            )
            active_sessions = cursor.fetchone()[0]

            cursor.execute("""
                SELECT content, COUNT(*) as count FROM messages
                WHERE role = 'user'
                GROUP BY content
                ORDER BY count DESC
                LIMIT 10
            """)
            top_questions = [{"question": row[0], "count": row[1]} for row in cursor.fetchall()]

        return StatsResponse(
            total_sessions=total_sessions,
            total_messages=total_messages,
            active_sessions=active_sessions,
            top_questions=top_questions,
        )
    except Exception as e:
        logger.error(f"获取统计失败: {e}")
        return StatsResponse(
            total_sessions=0,
            total_messages=0,
            active_sessions=0,
            top_questions=[],
        )


# ============ 用户管理接口 ============

@router.get("/users", response_model=List[UserInfo])
async def get_users(limit: int = Query(50), offset: int = Query(0), _=Depends(verify_admin_key)):
    """获取用户列表"""
    try:
        with db.connection() as conn:
            cursor = conn.cursor()

            db.execute(
                cursor,
                """
                SELECT user_id, user_name,
                       COUNT(DISTINCT session_id) as session_count,
                       MAX(last_active) as last_active
                FROM sessions
                GROUP BY user_id, user_name
                ORDER BY last_active DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            )

            users = []
            for row in cursor.fetchall():
                users.append(UserInfo(
                    user_id=row[0],
                    user_name=row[1] or row[0],
                    session_count=row[2],
                    last_active=str(row[3]),
                ))
        return users

    except Exception as e:
        logger.error(f"获取用户列表失败: {e}")
        return []


@router.get("/users/{user_id}/sessions")
async def get_user_sessions(user_id: str, _=Depends(verify_admin_key)):
    """获取用户的会话列表"""
    try:
        with db.connection() as conn:
            cursor = conn.cursor()

            db.execute(
                cursor,
                """
                SELECT session_id, created_at, last_active, status
                FROM sessions
                WHERE user_id = ?
                ORDER BY last_active DESC
                """,
                (user_id,),
            )

            sessions = []
            for row in cursor.fetchall():
                sessions.append({
                    "session_id": row[0],
                    "created_at": str(row[1]),
                    "last_active": str(row[2]),
                    "status": row[3],
                })
        return {"sessions": sessions}

    except Exception as e:
        logger.error(f"获取用户会话失败: {e}")
        return {"sessions": []}


# ============ 对话导出接口 ============

@router.get("/export/sessions")
async def export_sessions(
    user_id: Optional[str] = Query(None),
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None),
    _=Depends(verify_admin_key),
):
    """导出会话列表 (CSV)"""
    try:
        with db.connection() as conn:
            cursor = conn.cursor()

            query = "SELECT session_id, user_id, user_name, created_at, last_active, status FROM sessions WHERE 1=1"
            params = []

            if user_id:
                query += " AND user_id = ?"
                params.append(user_id)
            if start_date:
                query += " AND created_at >= ?"
                params.append(start_date)
            if end_date:
                query += " AND created_at <= ?"
                params.append(end_date)

            db.execute(cursor, query, params)
            sessions = cursor.fetchall()

        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["session_id", "user_id", "user_name", "created_at", "last_active", "status"])
        for session in sessions:
            writer.writerow(session)

        return Response(
            content=output.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=sessions.csv"}
        )

    except Exception as e:
        logger.error(f"导出会话失败: {e}")
        raise HTTPException(status_code=500, detail="导出失败")


@router.get("/export/messages/{session_id}")
async def export_messages(session_id: str, _=Depends(verify_admin_key)):
    """导出指定会话的消息 (CSV)"""
    try:
        with db.connection() as conn:
            cursor = conn.cursor()
            db.execute(
                cursor,
                """
                SELECT role, content, timestamp FROM messages
                WHERE session_id = ?
                ORDER BY timestamp ASC
                """,
                (session_id,),
            )
            messages = cursor.fetchall()

        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["role", "content", "timestamp"])
        for msg in messages:
            writer.writerow(msg)

        return Response(
            content=output.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": f"attachment; filename=messages_{session_id}.csv"}
        )

    except Exception as e:
        logger.error(f"导出消息失败: {e}")
        raise HTTPException(status_code=500, detail="导出失败")


@router.get("/export/all")
async def export_all(_=Depends(verify_admin_key)):
    """导出所有数据 (CSV)"""
    try:
        with db.connection() as conn:
            cursor = conn.cursor()

            cursor.execute("SELECT * FROM sessions")
            sessions = cursor.fetchall()

            cursor.execute("SELECT * FROM messages")
            messages = cursor.fetchall()

        output = io.StringIO()
        writer = csv.writer(output)

        writer.writerow(["=== 会话数据 ==="])
        writer.writerow(["session_id", "user_id", "user_name", "created_at", "last_active", "status", "manual_mode"])
        for s in sessions:
            writer.writerow(s)

        writer.writerow([])

        writer.writerow(["=== 消息数据 ==="])
        writer.writerow(["id", "session_id", "user_id", "role", "content", "content_type", "metadata", "timestamp"])
        for m in messages:
            writer.writerow(m)

        return Response(
            content=output.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=all_data.csv"}
        )

    except Exception as e:
        logger.error(f"导出全部数据失败: {e}")
        raise HTTPException(status_code=500, detail="导出失败")
