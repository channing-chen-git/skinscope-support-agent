@echo off
chcp 65001 >nul
echo ============================================
echo   SkinScope 智能客服系统 - 一键启动
echo ============================================
echo.

:: 1. 只清理 8080 端口占用的进程
echo [1/5] 清理端口 8080 占用...
for /f "tokens=5" %%a in ('netstat -ano ^| findstr :8080 ^| findstr LISTENING') do (
    echo   终止进程 PID: %%a
    taskkill /F /PID %%a 2>nul
)
timeout /t 2 /nobreak >nul

:: 2. 进入项目目录
echo [2/5] 进入项目目录...
cd /d "G:\AWM\SkinScopeSupportAgent"

:: 3. 后台启动服务
echo [3/5] 启动服务...
start /B python -X utf8 main.py > server.log 2>&1

:: 4. 等待服务启动
echo [4/5] 等待服务启动 (10秒)...
timeout /t 10 /nobreak >nul

:: 5. 检查是否启动成功
echo [5/5] 检查服务状态...
netstat -ano | findstr :8080 | findstr LISTENING >nul
if %errorlevel% equ 0 (
    echo   服务启动成功！
) else (
    echo   启动可能失败，请检查 server.log
)

echo.
echo ============================================
echo   聊天界面: http://localhost:8080
echo   管理后台: http://localhost:8080/admin
echo   API 文档: http://localhost:8080/docs
echo ============================================
echo   日志文件: server.log
echo   按 Ctrl+C 关闭此窗口（服务继续运行）
echo ============================================
echo.

pause
