@echo off
setlocal
set "ROOT_DIR=%~dp0"
set "RUNTIME_DIR=%ROOT_DIR%python_runtime"
set "PYTHON_EXE=%RUNTIME_DIR%\python.exe"
set "HF_HOME=%ROOT_DIR%.cache\huggingface"
set "TORCH_HOME=%ROOT_DIR%.cache\torch"
set "PIP_CACHE_DIR=%ROOT_DIR%.cache\pip"

echo ======================================================================
echo   4D-Anyone-LowVRAM Portable Installer
echo ======================================================================
echo.

if not exist "%PYTHON_EXE%" (
    echo [0/5] Bootstrapping portable Python 3.11 into python_runtime...
    if not exist "%RUNTIME_DIR%" mkdir "%RUNTIME_DIR%"
    powershell -NoProfile -ExecutionPolicy Bypass -Command "$ProgressPreference='SilentlyContinue'; $zip='%RUNTIME_DIR%\python-3.11.9-embed-amd64.zip'; Invoke-WebRequest -Uri 'https://www.python.org/ftp/python/3.11.9/python-3.11.9-embed-amd64.zip' -OutFile $zip; Expand-Archive -Path $zip -DestinationPath '%RUNTIME_DIR%' -Force; Remove-Item $zip; $pth='%RUNTIME_DIR%\python311._pth'; (Get-Content $pth) -replace '#import site','import site' | Set-Content $pth; Invoke-WebRequest -Uri 'https://bootstrap.pypa.io/get-pip.py' -OutFile '%RUNTIME_DIR%\get-pip.py'"
    if errorlevel 1 (
        echo Failed to bootstrap portable Python. Check internet access and retry.
        pause
        exit /b 1
    )
    "%PYTHON_EXE%" "%RUNTIME_DIR%\get-pip.py" --no-warn-script-location
    del "%RUNTIME_DIR%\get-pip.py"
)

set "PATH=%RUNTIME_DIR%;%RUNTIME_DIR%\Scripts;%PATH%"
"%PYTHON_EXE%" "%ROOT_DIR%scripts\install_portable.py" %*
set "EXIT_CODE=%ERRORLEVEL%"
echo.
pause
exit /b %EXIT_CODE%
