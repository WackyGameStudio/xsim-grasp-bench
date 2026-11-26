"""MJCF -> USD with the Isaac Sim MJCF importer (run through tools/isaac_entry.py convert)."""

from __future__ import annotations

import argparse
import time
import tomllib
from pathlib import Path

from ..manifest import sha256, write_json
from ..paths import ASSETS_DIR, REPO_ROOT
from ..robot import PANDA_MJCF

USD_DIR = ASSETS_DIR / "usd" / "panda"
PANDA_USD = USD_DIR / "panda" / "panda.usda"


def importer_version() -> str:
    import isaacsim.asset.importer.mjcf as m

    toml = Path(m.__file__).resolve().parents[5] / "config" / "extension.toml"
    with open(toml, "rb") as f:
        return tomllib.load(f)["package"]["version"]


def convert(mjcf: Path = PANDA_MJCF, out_dir: Path = USD_DIR) -> dict:
    import omni.kit.app

    omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.asset.importer.mjcf", True)
    from isaacsim.asset.importer.mjcf import MJCFImporter, MJCFImporterConfig

    try:
        import mujoco_usd_converter

        converter = getattr(mujoco_usd_converter, "__version__", None)
    except ImportError:
        converter = None
    t0 = time.perf_counter()
    usd = MJCFImporter(MJCFImporterConfig(mjcf_path=str(mjcf), usd_path=str(out_dir), import_scene=False)).import_mjcf()
    files = {p.relative_to(out_dir).as_posix(): sha256(p) for p in sorted(Path(out_dir).rglob("*"))
             if p.is_file() and p.name != "conversion.json"}
    info = {
        "schema": "xsim-conversion/v1",
        "source": {"path": Path(mjcf).resolve().relative_to(REPO_ROOT).as_posix(), "sha256": sha256(mjcf)},
        "usd": Path(usd).resolve().relative_to(REPO_ROOT).as_posix(),
        "importer": {"extension": "isaacsim.asset.importer.mjcf", "version": importer_version(),
                     "mujoco_usd_converter": converter},
        "config": {"import_scene": False, "other": "importer defaults"},
        "seconds": time.perf_counter() - t0,
        "files": files,
    }
    write_json(Path(out_dir) / "conversion.json", info)
    return info


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Convert the Panda MJCF to USD with the Isaac Sim MJCF importer")
    ap.parse_args(argv)
    info = convert()
    print(f"converted in {info['seconds']:.1f}s -> {info['usd']} ({len(info['files'])} files, importer "
          f"{info['importer']['version']})")
