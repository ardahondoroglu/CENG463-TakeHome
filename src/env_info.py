"""Write a compact hardware/software environment summary to results/ (txt + LaTeX table)."""
from __future__ import annotations

import ctypes
import os
import platform
import sys
from importlib.metadata import version

import pandas as pd

from src.common import RES, SEED, save_table


def ram_gb() -> str:
    try:
        if sys.platform == "win32":
            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MS()
            m.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return f"{m.ullTotalPhys / 2**30:.1f} GB"
        return f"{os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 2**30:.1f} GB"
    except Exception:  # noqa: BLE001
        return "unknown"


def main():
    rows = [("OS", platform.platform()), ("CPU", platform.processor() or platform.machine()),
            ("logical cores", str(os.cpu_count())), ("RAM", ram_gb()), ("GPU", "not used"),
            ("Python", platform.python_version()), ("random seed", str(SEED))]
    for pkg in ["scikit-learn", "numpy", "pandas", "scipy", "matplotlib"]:
        rows.append((pkg, version(pkg)))
    df = pd.DataFrame(rows, columns=["item", "value"])
    save_table(df, "environment", "Hardware and software environment used for all experiments.")
    (RES / "environment.txt").write_text("\n".join(f"{a}: {b}" for a, b in rows) + "\n")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
