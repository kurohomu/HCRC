"""Reproducibility manifest written next to result CSVs."""
from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys
from importlib import metadata
from pathlib import Path


_PACKAGES = ("numpy", "scipy", "torch", "pandas", "matplotlib", "popv", "scanpy")


def write_manifest(out_dir: Path, config_path: Path | None = None) -> Path:
    """Write ``manifest.json`` capturing the environment that produced the results.

    If ``config_path`` is given, the TOML is parsed and embedded under
    ``"config"``; the path itself is also recorded.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict = {
        "git_sha": _git_sha(),
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "python_version": sys.version,
        "package_versions": _package_versions(),
    }
    if config_path is not None:
        manifest["config_path"] = str(config_path)
        manifest["config"] = _read_toml(config_path)
    path = out_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, default=str))
    return path


def _git_sha() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


def _package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for name in _PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return versions


def _read_toml(path: Path) -> dict:
    try:
        import tomllib  # type: ignore[import-not-found]
    except ImportError:
        import tomli as tomllib  # type: ignore[no-redef]
    with path.open("rb") as handle:
        return tomllib.load(handle)
