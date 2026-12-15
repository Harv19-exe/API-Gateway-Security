@echo off
REM VI: Khoi dong bang Python phu hop; mo hinh that da dong goi, khong can GPU.
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
if exist ".venv\Scripts\python.exe" goto existing
if exist "%LocalAppData%\Programs\Python\Python310\python.exe" goto local310
py -3.10 -c "import sys" >nul 2>&1
if not errorlevel 1 goto py310
if exist "%LocalAppData%\Programs\Python\Python312\python.exe" goto local312
py -3.12 -c "import sys" >nul 2>&1
if not errorlevel 1 goto py312
echo Can Python 3.10 hoac 3.12 64-bit. Offline chi kiem chung Python 3.10.
exit /b 2
:existing
".venv\Scripts\python.exe" bootstrap.py run %*
exit /b %errorlevel%
:local310
"%LocalAppData%\Programs\Python\Python310\python.exe" bootstrap.py run %*
exit /b %errorlevel%
:py310
py -3.10 bootstrap.py run %*
exit /b %errorlevel%
:local312
"%LocalAppData%\Programs\Python\Python312\python.exe" bootstrap.py run %*
exit /b %errorlevel%
:py312
py -3.12 bootstrap.py run %*
exit /b %errorlevel%
