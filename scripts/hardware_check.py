#!/usr/bin/env python3
"""StyleLens hardware probe (standard library only; run it on the machine that will train/serve the models).

    python scripts/hardware_check.py          # prints a report and a recommended model tier
    python scripts/hardware_check.py --json   # machine-readable, saved to scripts/hardware_report.json
"""
import argparse
import json
import os
import platform
import shutil
import subprocess
import sys


def run(cmd):
    try:
        exe = shutil.which(cmd[0])  # resolves npm.cmd on Windows
        if exe is None:
            return ""
        return subprocess.run([exe] + cmd[1:], capture_output=True, text=True, timeout=15).stdout.strip()
    except Exception:
        return ""


def ram_gb():
    try:
        if sys.platform.startswith("linux"):
            for line in open("/proc/meminfo"):
                if line.startswith("MemTotal"):
                    return round(int(line.split()[1]) / 1024 / 1024, 1)
        if sys.platform == "darwin":
            return round(int(run(["sysctl", "-n", "hw.memsize"])) / 1024 ** 3, 1)
        if sys.platform.startswith("win"):
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("l", ctypes.c_ulong), ("m", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                            ("a", ctypes.c_ulonglong), ("b", ctypes.c_ulonglong), ("c", ctypes.c_ulonglong),
                            ("d", ctypes.c_ulonglong), ("e", ctypes.c_ulonglong), ("f", ctypes.c_ulonglong)]
            ms = MS(); ms.l = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
            return round(ms.total / 1024 ** 3, 1)
    except Exception:
        pass
    return None


def gpu():
    info = {"nvidia": [], "torch_cuda": None, "torch_mps": None, "torch_version": None}
    out = run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
    for line in out.splitlines():
        n, mem, drv = [x.strip() for x in line.split(",")]
        info["nvidia"].append({"name": n, "vram": mem, "driver": drv})
    try:
        import torch
        info["torch_version"] = torch.__version__
        info["torch_cuda"] = bool(torch.cuda.is_available())
        info["torch_mps"] = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    except Exception:
        pass
    return info


def tier(r):
    vram = 0.0
    for g in r["gpu"]["nvidia"]:
        try:
            vram = max(vram, float(g["vram"].split()[0]) / 1024)
        except Exception:
            pass
    ram = r["ram_gb"] or 0
    if vram >= 12 and ram >= 16:
        return "A: GPU >=12 GB. Fine-tune YOLOv8n/s at 640px, ResNet50/ViT-B/16 attribute heads, LoRA on FLAN-T5-Small."
    if vram >= 6:
        return "B: GPU 6-12 GB. YOLOv8n at 512px (batch 16), EfficientNet-B0/ResNet50 heads, LoRA FLAN-T5-Small (batch 8)."
    if r["gpu"]["torch_mps"]:
        return "C: Apple Silicon (MPS). YOLOv8n at 416-512px small batches, frozen-backbone heads; expect slow training."
    if ram >= 8:
        return "D: CPU only. Inference with pretrained models + train only small heads / LoRA on small subsets; use free Colab/Kaggle GPU for detector training."
    return "E: <8 GB RAM, CPU only. Inference with the lightest models (YOLOv8n, EfficientNet-B0, CLIP ViT-B/32); do not train locally."


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--json", action="store_true"); a = ap.parse_args()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    du = shutil.disk_usage(root)
    r = {
        "os": platform.platform(), "python": sys.version.split()[0], "node": run(["node", "--version"]) or None,
        "npm": run(["npm", "--version"]) or None, "git": run(["git", "--version"]) or None,
        "cpu": platform.processor() or platform.machine(), "cpu_cores": os.cpu_count(), "ram_gb": ram_gb(),
        "disk_free_gb": round(du.free / 1024 ** 3, 1), "gpu": gpu(),
    }
    r["recommended_tier"] = tier(r)
    if a.json:
        p = os.path.join(root, "scripts", "hardware_report.json")
        json.dump(r, open(p, "w"), indent=2); print(json.dumps(r, indent=2)); print("saved", p); return
    print("StyleLens hardware report\n" + "-" * 26)
    for k, v in r.items():
        print(f"{k:18s}: {v}")
    warn = []
    if r["node"] is None: warn.append("Node.js not found (need 18+).")
    elif int(r["node"].lstrip("v").split(".")[0]) < 18: warn.append("Node.js is older than 18.")
    if tuple(map(int, r["python"].split(".")[:2])) < (3, 10): warn.append("Python is older than 3.10 (code uses `X | None` syntax).")
    if r["disk_free_gb"] < 25: warn.append("Less than 25 GB free: datasets + checkpoints will not fit comfortably.")
    for w in warn: print("WARNING:", w)


if __name__ == "__main__":
    main()
