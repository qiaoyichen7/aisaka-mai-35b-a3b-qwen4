@echo off
chcp 65001 >nul
setlocal
set "EDGE=C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
if not exist "%EDGE%" set "EDGE=C:\Program Files\Microsoft\Edge\Application\msedge.exe"
for %%I in ("%~dp0..\web\mai_wechat.html") do set "PAGE=%%~fI"
if not exist "%PAGE%" (
  echo [ERROR] 找不到聊天页面: %PAGE%
  pause
  exit /b 1
)
if not exist "%EDGE%" (
  echo Edge not found, opening with default browser...
  start "" "%PAGE%"
  exit /b 0
)
rem 独立配置目录 + 自动允许麦克风：语音输入不再每次弹权限框
set "PROFILE=%LOCALAPPDATA%\MaiWeChatEdge"
set "PAGEURL=%PAGE:\=/%"
start "" "%EDGE%" --user-data-dir="%PROFILE%" --use-fake-ui-for-media-stream --no-first-run --no-default-browser-check --disable-features=msEdgeFirstRunExperience --window-size=1240,860 "file:///%PAGEURL%"
exit /b 0
