@echo off
rem Abre o headtracker com dois cliques. Na primeira vez, instala o que falta.
title Headtracker
cd /d "%~dp0"

if not exist face.py (
    echo Os outros arquivos do programa nao estao aqui.
    echo Extraia o zip inteiro para uma pasta e abra o iniciar.bat de la.
    goto fim
)

set "PYTHON=python"
for %%P in (py.exe) do if not "%%~$PATH:P"=="" set "PYTHON=py -3"
%PYTHON% --version
if %errorlevel% neq 0 (
    echo Nao achei o Python neste computador.
    echo Instale a versao de 64 bits em https://www.python.org/downloads/
    echo e marque a opcao "Add python.exe to PATH" na instalacao.
    goto fim
)

if exist .venv\pronto goto abrir
echo Preparando pela primeira vez. Pode levar alguns minutos.
echo.
%PYTHON% -m venv .venv
if %errorlevel% neq 0 goto falhou
.venv\Scripts\python -m pip install -r requirements.txt
if %errorlevel% neq 0 goto falhou
echo ok> .venv\pronto

:abrir
echo Abrindo o headtracker. Deixe esta janela aberta enquanto usa.
.venv\Scripts\python head_tracking_pose.py
if %errorlevel% equ 0 exit /b

:falhou
echo.
echo Nao deu certo. O motivo esta no texto acima.

:fim
echo.
pause
