@echo off
setlocal
set "ROOT_DIR=%~dp0"
if exist "%ROOT_DIR%python_runtime\python.exe" (
    set "PYTHON_EXE=%ROOT_DIR%python_runtime\python.exe"
    set "PATH=%ROOT_DIR%python_runtime;%ROOT_DIR%python_runtime\Scripts;%PATH%"
) else (
    set "PYTHON_EXE=python"
)

:menu
cls
echo ======================================================================
echo   4D-Anyone-LowVRAM Model Quantizer
echo ======================================================================
echo.
echo   Select the quantized model format to build from models\4danyone\model.safetensors:
echo.
echo   [1] INT8    (16GB VRAM)
echo   [2] NVFP4   (8GB VRAM - NVIDIA RTX 50-series / Blackwell+)
echo   [3] Q4_K_M  (8GB VRAM - NVIDIA RTX 40-series and older)
echo   [4] Build ALL formats (INT8 + NVFP4 + Q4_K_M)
echo   [5] Exit
echo.
set /p CHOICE="Enter your choice (1-5): "

if "%CHOICE%"=="1" set "QMODE=int8" & goto run_quant
if "%CHOICE%"=="2" set "QMODE=nvfp4" & goto run_quant
if "%CHOICE%"=="3" set "QMODE=q4_k_m" & goto run_quant
if "%CHOICE%"=="4" set "QMODE=all" & goto run_quant
if "%CHOICE%"=="5" exit /b 0
goto menu

:run_quant
echo.
echo Building %QMODE% checkpoint...
"%PYTHON_EXE%" "%ROOT_DIR%scripts\quantize_model.py" --mode %QMODE%
echo.
if errorlevel 1 (
    echo Quantization failed. Make sure base models are downloaded in models\4danyone\.
) else (
    echo Quantization completed successfully!
)
pause
