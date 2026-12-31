@echo off
rem Texty su bez diakritiky zamerne, cmd s UTF-8 zle hlada navestia.
title Orakulum pre pocitac
cd /d "%~dp0"
set "UV=uv"
where uv >nul 2>nul && goto spusti
set "UV=%LOCALAPPDATA%\Orakulum\uv\uv.exe"
if exist "%UV%" goto spusti
echo.
echo   Prve spustenie: stahujem uv, ktory pripravi Python a PyTorch.
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; $env:UV_INSTALL_DIR=$env:LOCALAPPDATA+'\Orakulum\uv'; $env:UV_NO_MODIFY_PATH='1'; irm https://astral.sh/uv/install.ps1 | iex"
if not exist "%UV%" (
  echo   uv sa nepodarilo stiahnut. Skontroluj internet a spusti Spusti.bat znova.
  pause
  exit /b 1
)
:spusti
echo.
echo   Pripravujem program. Prvy raz sa stahuju asi 3 GB, potom uz startuje hned.
echo   Ked sa Windows opyta na siet, povol sukromne siete, inak ta telefon nenajde.
set "UV_PROJECT_ENVIRONMENT=%LOCALAPPDATA%\Orakulum\prostredie"
"%UV%" run --frozen --no-dev python -m orakulum_pc %*
if errorlevel 1 pause
