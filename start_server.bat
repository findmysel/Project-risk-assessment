@echo off
echo ================================================================================
echo 启动铜矿产业链智能风险评估系统 - API服务器
echo ================================================================================
echo.

echo [1/2] 检查Python环境...
python --version
if errorlevel 1 (
    echo [FAIL] Python未安装或未添加到PATH
    pause
    exit /b 1
)

echo.
echo [2/2] 启动API服务器...
echo.
echo 访问地址: http://localhost:5000
echo 按 Ctrl+C 停止服务器
echo.

python api_server.py

pause
