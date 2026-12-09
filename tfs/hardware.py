"""Describe the machine a benchmark ran on, for honest reporting of timings."""

from __future__ import annotations

import os
import platform
import subprocess

import torch


def cpu_name() -> str:
    """The CPU's marketing name where the OS exposes it, else platform.processor()."""
    try:
        if platform.system() == "Windows":
            import winreg
            key_path = "/".join(["HARDWARE", "DESCRIPTION", "System", "CentralProcessor", "0"]).replace("/", chr(92))
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        if platform.system() == "Linux":
            with open("/proc/cpuinfo", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        if platform.system() == "Darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001 - any failure falls back to the generic description
        pass
    return platform.processor() or platform.machine()


def hardware() -> dict:
    info = {"cpu": cpu_name(), "cpu_count": os.cpu_count(), "torch_threads": torch.get_num_threads(), "device": "cpu",
            "torch": torch.__version__, "python": platform.python_version(), "os": platform.platform()}
    try:
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().total / 2 ** 30, 1)
    except ImportError:
        pass
    return info
