@echo off
rem MegaLlama для Windows (cmd.exe):
rem   megallama doctor
rem   megallama serve
rem Скрипт запускает Python-модуль из соседней папки репозитория.
setlocal
set "SCRIPT_DIR=%~dp0"
set "PYTHONPATH=%SCRIPT_DIR%..;%PYTHONPATH%"
where py >nul 2>nul
if %errorlevel%==0 (
    py -3 -m megallama %*
) else (
    python -m megallama %*
)
endlocal
