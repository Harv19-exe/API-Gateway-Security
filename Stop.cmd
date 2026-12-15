@echo off
REM VI: Server tu dung qua kenh file cua source nay; khong taskkill hay leo quyen.
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONUTF8=1"
if not exist ".venv\Scripts\python.exe" (
 echo Chua co runtime cua source nay. Khong tim/kill server ben ngoai.
 exit /b 2
)
".venv\Scripts\python.exe" -m alpha.stop %*
exit /b %errorlevel%
