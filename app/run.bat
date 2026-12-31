@echo off
cd /d "%~dp0"
echo ================================================
echo Cattle Weight AI - Pilot
echo ================================================
py -3.13 -m streamlit run app.py
pause
