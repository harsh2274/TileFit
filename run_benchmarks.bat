@echo off
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1

"C:\msys64\usr\bin\bash.exe" -c "export PATH=/usr/bin:/ucrt64/bin:$PATH; cd /e/Parallel-WebP-main; ./driver_code.sh Kodak_dataset Eval_output/run1"
exit /b %ERRORLEVEL%