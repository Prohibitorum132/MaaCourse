@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "MAACOURSE_PYTHON=%~dp0..\python\python.exe"
if not exist "%MAACOURSE_PYTHON%" set "MAACOURSE_PYTHON=%~dp0..\.venv\Scripts\python.exe"
if not exist "%MAACOURSE_PYTHON%" set "MAACOURSE_PYTHON=python"
"%MAACOURSE_PYTHON%" "%~dp0main.py" %*
set "MAACOURSE_EXIT_CODE=%ERRORLEVEL%"
if not "%MAACOURSE_EXIT_CODE%"=="0" if "%~1"=="" pause
popd
exit /b %MAACOURSE_EXIT_CODE%
