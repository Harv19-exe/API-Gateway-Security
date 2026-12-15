@echo off
REM VI: Core suite duoc goi ro bang --core; mac dinh van yeu cau pytest day du.
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
if not exist ".venv\Scripts\python.exe" (
 echo Chay Run.cmd hoac bo cai offline de tao venv truoc.
 exit /b 2
)
".venv\Scripts\python.exe" bootstrap.py test %*
exit /b %errorlevel%
