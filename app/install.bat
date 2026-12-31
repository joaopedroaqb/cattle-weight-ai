@echo off
cd /d "%~dp0"
echo ================================================
echo Cattle Weight AI - Instalacao
echo ================================================
py -3.13 -m pip install -U streamlit plotly pandas numpy Pillow
echo.
echo Observacao: torch/torchvision ja fazem parte do seu ambiente atual.
echo Se o app reclamar de torch, rode:
echo py -3.13 -m pip install torch torchvision
echo.
pause
