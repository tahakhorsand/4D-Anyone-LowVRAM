@echo off
setlocal
set "ROOT_DIR=%~dp0"
if exist "%ROOT_DIR%python_runtime\python.exe" (
    set "PYTHON_EXE=%ROOT_DIR%python_runtime\python.exe"
    set "PATH=%ROOT_DIR%python_runtime;%ROOT_DIR%python_runtime\Scripts;%PATH%"
) else (
    set "PYTHON_EXE=python"
)
set "HF_HOME=%ROOT_DIR%.cache\huggingface"
set "TORCH_HOME=%ROOT_DIR%.cache\torch"
set "PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512"

echo ======================================================================
echo Launching Official 4DAnyone Space Web GUI...
echo Opening browser at http://127.0.0.1:7861
echo ======================================================================
echo.

if "%~1"=="" (
    "%PYTHON_EXE%" "%ROOT_DIR%app.py" --server_port 7861
) else (
    "%PYTHON_EXE%" "%ROOT_DIR%app.py" %*
)
pause
