@echo off
setlocal
cd /d "%~dp0"
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
nvcc -O2 --std=c++17 -Xcompiler "/EHsc /O2" gpu_lossless_encode.cu -o gpu_lossless_encode.exe
exit /b %ERRORLEVEL%
