"""Timing protocol and hardware/software description.

A time is the minimum wall time over `TIMING_REPEATS` runs, except that a
run slower than `TIMING_SLOW_S` is not repeated. Device work is synchronised
before the clock stops.
"""

from __future__ import annotations

import os
import platform
import subprocess
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from . import config as cfg
from .methods import sync


def time_it(fn: Callable[[], Any], device: torch.device | None = None) -> tuple[float, Any]:
    best, out = np.inf, None
    for _ in range(cfg.TIMING_REPEATS):
        out = None  # free the previous result before the next run
        if device is not None:
            sync(device)
        t0 = time.perf_counter()
        out = fn()
        if device is not None:
            sync(device)
        best = min(best, time.perf_counter() - t0)
        if best > cfg.TIMING_SLOW_S:
            break
    return best, out


def set_threads(n: int) -> None:
    """Limit torch (and, for child processes, BLAS) to n threads."""
    torch.set_num_threads(n)
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = str(n)


def _cmd(args: list[str]) -> str:
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def hardware_info() -> dict[str, str]:
    import fpsketch
    import numba
    import rdkit
    import scipy

    info = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": _cmd(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor(),
        "cpu_count": str(os.cpu_count()),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch": torch.__version__,
        "numba": numba.__version__,
        "torch_threads": str(torch.get_num_threads()),
        "rdkit": rdkit.__version__,
        "fpsketch": fpsketch.__version__,
        "mps_available": str(torch.backends.mps.is_available()),
    }
    mem = _cmd(["sysctl", "-n", "hw.memsize"])
    if mem:
        info["ram_gb"] = f"{int(mem) / 2**30:.0f}"
    elif os.path.exists("/proc/meminfo"):
        with open("/proc/meminfo") as f:
            info["ram_gb"] = f"{int(f.readline().split()[1]) / 2**20:.0f}"
    if platform.system() == "Darwin":
        info["model"] = _cmd(["sysctl", "-n", "hw.model"])
    return info


def time_similarity(method, rep, devices: list[torch.device], keep: torch.device | None = None):
    """Time every similarity implementation of `method` on every device and
    keep the fastest per device. Returns ({device: s}, {device: impl},
    estimate computed on `keep` (or None))."""
    times, impls, est = {}, {}, None
    for dev in devices:
        best = (np.inf, None, None)
        for name, fn in method.sims.items():
            try:
                t, out = time_it(lambda: fn(method.tensor(rep, dev)), dev)
            except (RuntimeError, NotImplementedError) as e:  # an op missing on MPS
                print(f"  {method.key} [{name}] unavailable on {dev}: {str(e).splitlines()[0]}")
                continue
            if t < best[0]:
                best = (t, name, out if dev == keep else None)
        times[dev.type], impls[dev.type] = best[0], best[1]
        if dev == keep:
            est = best[2]
    return times, impls, est
