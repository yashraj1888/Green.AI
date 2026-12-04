"""Automatic hardware detection (CPU, RAM, NVIDIA / Apple GPU)."""
import os
import platform
import shutil
import subprocess

import psutil

# Approximate board power (TDP, watts). First match wins, so specific names come first.
GPU_TDP = {
    "H100": 700, "A100": 400, "L40S": 350, "L4": 72, "T4": 70, "V100": 300, "P100": 250,
    "RTX 4090": 450, "RTX 4080": 320, "RTX 4070": 200, "RTX 4060": 115,
    "RTX 3090": 350, "RTX 3080": 320, "RTX 3070": 220, "RTX 3060": 170,
    "RTX 3050": 130, "GTX 1660": 120, "GTX 1650": 75,
}
DEFAULT_GPU_TDP = 200
LAPTOP_GPU_TDP = 100


def gpu_tdp(name):
    upper = name.upper()
    if "LAPTOP" in upper or "MOBILE" in upper:
        return LAPTOP_GPU_TDP
    for key, watts in GPU_TDP.items():
        if key in upper:
            return watts
    return DEFAULT_GPU_TDP


def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def cpu_name():
    system = platform.system()
    name = ""
    if system == "Linux":
        try:
            with open("/proc/cpuinfo") as f:
                name = next((l.split(":", 1)[1].strip() for l in f if l.startswith("model name")), "")
        except OSError:
            pass
    elif system == "Darwin":
        name = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
    elif system == "Windows":
        name = _run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"])
    return name or platform.processor() or "Unknown CPU"


def estimate_cpu_tdp(name, cores):
    """Rough TDP estimate; the user can override it in the dashboard."""
    upper = name.upper()
    if any(k in upper for k in ("EPYC", "XEON", "THREADRIPPER")):
        return min(350, max(65, cores * 7))
    if "APPLE" in upper:
        return 30
    if any(k in upper for k in ("U ", "-U", "1235U", "1335U")) or upper.endswith("U"):
        return 20
    if any(k in upper for k in ("HX", "HS")) or upper.split("@")[0].strip().endswith("H"):
        return 45
    return min(125, max(35, cores * 10))


def nvidia_query(fields):
    """Return one list of values per NVIDIA GPU, or [] when there is none."""
    if not shutil.which("nvidia-smi"):
        return []
    out = _run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"])
    return [[v.strip() for v in line.split(",")] for line in out.splitlines() if line.strip()]


def detect():
    cores = os.cpu_count() or 1
    name = cpu_name()
    gpus = []
    for row in nvidia_query("name,memory.total,power.limit"):
        try:
            limit = float(row[2])
        except (ValueError, IndexError):
            limit = gpu_tdp(row[0])
        gpus.append({"name": row[0], "memory_gb": round(float(row[1]) / 1024, 1), "tdp_w": limit})
    if not gpus and platform.system() == "Darwin" and platform.machine() == "arm64":
        gpus.append({"name": "Apple Silicon GPU", "memory_gb": 0.0, "tdp_w": 20})
    return {
        "os": f"{platform.system()} {platform.release()}",
        "cpu_name": name,
        "cpu_cores": cores,
        "cpu_tdp_w": estimate_cpu_tdp(name, cores),
        "ram_gb": round(psutil.virtual_memory().total / 1024**3, 1),
        "gpus": gpus,
        "gpu_name": gpus[0]["name"] if gpus else "None",
        "gpu_count": len(gpus),
        "gpu_tdp_w": gpus[0]["tdp_w"] if gpus else 0,
    }
