@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "VENV=%CD%\.venv\Scripts\python.exe"
if not exist "%VENV%" (
    echo Crie o ambiente e instale as dependencias como descrito no README.md.
    goto :erro
)
"%VENV%" -X utf8 scripts\verificar.py
if errorlevel 1 goto :erro
cd /d app || goto :erro
"%VENV%" -m streamlit run app.py --server.address 127.0.0.1
if errorlevel 1 goto :erro
popd
exit /b 0
:erro
popd
pause
exit /b 1
