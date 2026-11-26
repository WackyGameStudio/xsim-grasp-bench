"""Result manifests: everything needed to say where a number came from."""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

from .paths import REPO_ROOT


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


# Paths whose uncommitted changes could change a result. Result files written by other runs do not count.
CODE_PATHS = ("src", "tools", "assets/franka_emika_panda", "pyproject.toml", "uv.lock")


def git_state() -> dict:
    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--", *CODE_PATHS)
    return {"commit": commit or "uncommitted", "code_dirty": bool(status) if status is not None else None,
            "code_paths": list(CODE_PATHS)}


def host_info() -> dict:
    """CPU model and the SIMD extensions NumPy dispatches to: floating-point results can depend on both."""
    cpu = platform.processor() or None
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                cpu = str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    try:
        simd = np.show_config(mode="dicts")["SIMD Extensions"]
    except Exception:  # noqa: BLE001 - informational only
        simd = None
    blas = None
    try:  # which BLAS kernel set was picked for this CPU (OpenBLAS DYNAMIC_ARCH); dev dependency, optional
        from threadpoolctl import threadpool_info

        np.linalg.inv(np.eye(2))  # make sure NumPy's BLAS is loaded
        blas = [{k: i.get(k) for k in ("internal_api", "version", "architecture")}
                for i in threadpool_info() if i.get("user_api") == "blas"]
    except Exception:  # noqa: BLE001 - informational only
        pass
    return {"cpu": cpu, "numpy_simd": simd, "blas": blas,
            "npy_disable_cpu_features": os.environ.get("NPY_DISABLE_CPU_FEATURES"),
            "openblas_coretype": os.environ.get("OPENBLAS_CORETYPE")}


def build_manifest(experiment: str, params: dict, assets: dict[str, Path], versions: dict | None = None) -> dict:
    return {
        "schema": "xsim-manifest/v1",
        "experiment": experiment,
        "created_utc": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
        "params": params,
        "git": git_state(),
        "assets": {name: {"path": Path(p).resolve().relative_to(REPO_ROOT).as_posix(), "sha256": sha256(p)}
                   for name, p in assets.items()},
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__, **(versions or {})},
        "platform": platform.platform(),
        "host": host_info(),
    }


def write_json(path: str | Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=1, sort_keys=False)
        f.write("\n")
