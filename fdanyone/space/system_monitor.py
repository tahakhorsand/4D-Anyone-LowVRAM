import os
from pathlib import Path

try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    psutil = None
    PSUTIL_AVAILABLE = False

def _resolve_nvml_index() -> int:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible:
        first = visible.split(",")[0].strip()
        if first.isdigit():
            return int(first)
    return 0

try:
    import pynvml
    pynvml.nvmlInit()
    NVML_AVAILABLE = True
    NVML_HANDLE = pynvml.nvmlDeviceGetHandleByIndex(_resolve_nvml_index())
    GPU_NAME = pynvml.nvmlDeviceGetName(NVML_HANDLE)
    if isinstance(GPU_NAME, bytes):
        GPU_NAME = GPU_NAME.decode("utf-8")
except Exception:
    NVML_AVAILABLE = False
    NVML_HANDLE = None
    GPU_NAME = "GPU Not Detected"

ASSETS = Path(__file__).with_name("assets")
SYS_MONITOR_JS = (ASSETS / "system_monitor.js").read_text(encoding="utf-8")
SYS_MONITOR_HTML = '<div id="hw-monitor-anchor" style="display:none !important; width:0; height:0; margin:0; padding:0; border:none;"></div>'

def get_live_metrics_dict() -> dict:
    threads = 0
    if PSUTIL_AVAILABLE and psutil is not None:
        try:
            cpu_pct = psutil.cpu_percent()
            sys_mem = psutil.virtual_memory()
            ram_used_gb = sys_mem.used / (1024**3)
            ram_total_gb = sys_mem.total / (1024**3)
            ram_pct = sys_mem.percent
            threads = psutil.cpu_count(logical=True) or 0
        except Exception:
            cpu_pct, ram_used_gb, ram_total_gb, ram_pct = 0.0, 0.0, 0.0, 0.0
    else:
        cpu_pct, ram_used_gb, ram_total_gb, ram_pct = 0.0, 0.0, 0.0, 0.0

    if NVML_AVAILABLE and NVML_HANDLE is not None:
        try:
            mem_info = pynvml.nvmlDeviceGetMemoryInfo(NVML_HANDLE)
            gpu_used_gb = mem_info.used / (1024**3)
            gpu_total_gb = mem_info.total / (1024**3)
            gpu_vram_pct = (mem_info.used / mem_info.total) * 100.0 if mem_info.total > 0 else 0.0

            util_info = pynvml.nvmlDeviceGetUtilizationRates(NVML_HANDLE)
            gpu_util_pct = util_info.gpu

            gpu_temp = pynvml.nvmlDeviceGetTemperature(NVML_HANDLE, pynvml.NVML_TEMPERATURE_GPU)
            gpu_power = pynvml.nvmlDeviceGetPowerUsage(NVML_HANDLE) / 1000.0
        except Exception:
            gpu_used_gb, gpu_total_gb, gpu_vram_pct = 0.0, 0.0, 0.0
            gpu_util_pct, gpu_temp, gpu_power = 0, 0, 0.0
    else:
        gpu_used_gb, gpu_total_gb, gpu_vram_pct = 0.0, 0.0, 0.0
        gpu_util_pct, gpu_temp, gpu_power = 0, 0, 0.0

    return {
        "gpu_name": GPU_NAME,
        "gpu_used": f"{gpu_used_gb:.2f}",
        "gpu_total": f"{gpu_total_gb:.1f}",
        "gpu_pct": round(gpu_vram_pct, 1),
        "gpu_load": gpu_util_pct,
        "gpu_temp": gpu_temp,
        "gpu_power": round(gpu_power),
        "ram_used": f"{ram_used_gb:.1f}",
        "ram_total": f"{ram_total_gb:.0f}",
        "ram_pct": round(ram_pct, 1),
        "cpu_pct": round(cpu_pct, 1),
        "threads": threads,
    }
