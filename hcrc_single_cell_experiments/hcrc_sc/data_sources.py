#!/usr/bin/env python3
"""Data-source acquisition for HCRC single-cell experiments.

The default action is intentionally conservative: read the source registry,
create a reproducible manifest, and do not download atlas-scale H5AD files.
Use --download --allow-large-download for explicit data transfer.
"""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import platform
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from .utils import package_root


EXPERIMENT_ROOT = package_root()


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path} did not parse to a YAML mapping")
    return data


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not_installed"


def resolve_experiment_path(path_value: str | None) -> Path | None:
    if not path_value:
        return None
    path = Path(path_value)
    if path.is_absolute():
        return path
    return EXPERIMENT_ROOT / path


def load_config_and_registry(config_path: Path) -> tuple[dict[str, Any], dict[str, Any], Path]:
    config = load_yaml(config_path)
    if "sources" in config:
        return config, config, config_path

    registry_value = config.get("data_source_registry")
    if not registry_value:
        raise ValueError(
            f"{config_path} is not a source registry and does not define data_source_registry"
        )
    registry_path = Path(registry_value)
    if not registry_path.is_absolute():
        registry_path = EXPERIMENT_ROOT / registry_path
    return config, load_yaml(registry_path), registry_path


def selected_source_keys(config: dict[str, Any], registry: dict[str, Any]) -> list[str]:
    keys = config.get("selected_sources")
    if keys is None:
        keys = list(registry.get("sources", {}).keys())
    missing = [key for key in keys if key not in registry.get("sources", {})]
    if missing:
        raise KeyError(f"Unknown source keys in config: {missing}")
    return list(keys)


def local_target(access: dict[str, Any]) -> str:
    for key in ("local_path", "local_dir", "collection_manifest"):
        if access.get(key):
            return access[key]
    return ""


def manifest_record(source_key: str, source: dict[str, Any]) -> dict[str, Any]:
    access = source.get("access", {}) or {}
    publication = source.get("publication", {}) or {}
    portals = source.get("portals", {}) or {}
    expected_cells = (
        source.get("expected_cells")
        or source.get("expected_cells_first_release")
        or source.get("expected_cells_current")
        or ""
    )
    return {
        "source_key": source_key,
        "tier": source.get("tier", ""),
        "dataset_name": source.get("dataset_name", ""),
        "display_name": source.get("display_name", ""),
        "role": source.get("role", ""),
        "organism": source.get("organism", ""),
        "modality": source.get("modality", ""),
        "preferred": source.get("preferred", ""),
        "expected_cells": expected_cells,
        "publication_doi": publication.get("doi", ""),
        "publication_url": publication.get("url", ""),
        "access_kind": access.get("kind", ""),
        "collection_id": access.get("collection_id", ""),
        "dataset_id": access.get("dataset_id", ""),
        "direct_h5ad_url": access.get("direct_h5ad_url") or "",
        "cellxgene_collection_url": portals.get("cellxgene_collection_url", ""),
        "cellxgene_explorer_url": portals.get("cellxgene_explorer_url", ""),
        "local_target": local_target(access),
    }


def write_manifest(records: list[dict[str, Any]], json_path: Path, tsv_path: Path) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    tsv_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at_unix": time.time(),
        "experiment_root": str(EXPERIMENT_ROOT),
        "software": software_versions(),
        "records": records,
    }
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)

    fieldnames = [
        "source_key",
        "tier",
        "dataset_name",
        "display_name",
        "role",
        "organism",
        "modality",
        "preferred",
        "expected_cells",
        "publication_doi",
        "publication_url",
        "access_kind",
        "collection_id",
        "dataset_id",
        "direct_h5ad_url",
        "cellxgene_collection_url",
        "cellxgene_explorer_url",
        "local_target",
    ]
    with tsv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for record in records:
            writer.writerow({key: record.get(key, "") for key in fieldnames})


def software_versions() -> dict[str, str]:
    return {
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "pyyaml": package_version("PyYAML"),
        "requests": package_version("requests"),
        "cellxgene_census": package_version("cellxgene-census"),
    }


def open_census(census_version: str | None):
    import cellxgene_census

    if not census_version or census_version == "latest":
        return cellxgene_census.open_soma()
    return cellxgene_census.open_soma(census_version=census_version)


def get_source_h5ad_uri(dataset_id: str, census_version: str | None) -> dict[str, Any]:
    import cellxgene_census

    kwargs: dict[str, Any] = {}
    if census_version and census_version != "latest":
        kwargs["census_version"] = census_version
    try:
        uri = cellxgene_census.get_source_h5ad_uri(dataset_id, **kwargs)
    except TypeError:
        uri = cellxgene_census.get_source_h5ad_uri(dataset_id)
    if isinstance(uri, dict):
        return uri
    return {"uri": uri}


def resolve_collection_manifest(
    source_key: str,
    source: dict[str, Any],
    census_version: str | None,
) -> Path:
    access = source.get("access", {}) or {}
    collection_id = access.get("collection_id")
    if not collection_id:
        raise ValueError(f"{source_key} has no collection_id")

    out_path = resolve_experiment_path(access.get("collection_manifest"))
    if out_path is None:
        out_path = EXPERIMENT_ROOT / "metadata" / f"{source_key}_cellxgene_datasets.tsv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    census = open_census(census_version)
    try:
        datasets = census["census_info"]["datasets"].read().concat().to_pandas()
    finally:
        census.close()

    subset = datasets[datasets["collection_id"] == collection_id].copy()
    if subset.empty:
        raise RuntimeError(
            f"No CELLxGENE Census datasets found for collection_id={collection_id}"
        )
    subset.to_csv(out_path, sep="\t", index=False)
    return out_path


def resolve_census_metadata(
    source_key: str,
    source: dict[str, Any],
    census_version: str | None,
) -> dict[str, Any]:
    access = source.get("access", {}) or {}
    kind = access.get("kind")
    if kind == "cellxgene_source_h5ad":
        dataset_id = access.get("dataset_id")
        if not dataset_id:
            raise ValueError(f"{source_key} has no dataset_id")
        return {"source_h5ad_uri": get_source_h5ad_uri(dataset_id, census_version)}
    if kind == "cellxgene_collection":
        manifest = resolve_collection_manifest(source_key, source, census_version)
        return {"collection_manifest": str(manifest)}
    if kind == "cellxgene_census_query":
        return {
            "query_plan": {
                "organism": access.get("organism"),
                "obs_value_filter": access.get("obs_value_filter"),
                "census_version": access.get("census_version", census_version),
            }
        }
    return {}


def download_url(url: str, output_path: Path, overwrite: bool = False) -> None:
    import requests

    if output_path.exists() and not overwrite:
        print(f"SKIP existing file: {output_path}")
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(output_path.suffix + ".part")

    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        with temp_path.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
    shutil.move(str(temp_path), str(output_path))


def download_source_h5ad(
    source_key: str,
    source: dict[str, Any],
    census_version: str | None,
    overwrite: bool,
) -> None:
    access = source.get("access", {}) or {}
    kind = access.get("kind")
    if kind != "cellxgene_source_h5ad":
        raise ValueError(f"{source_key} is {kind}; only single source H5AD download is supported")

    output_path = resolve_experiment_path(access.get("local_path"))
    if output_path is None:
        raise ValueError(f"{source_key} does not define access.local_path")

    direct_url = access.get("direct_h5ad_url")
    if direct_url:
        print(f"Downloading {source_key} from direct H5AD URL to {output_path}")
        download_url(direct_url, output_path, overwrite=overwrite)
        return

    dataset_id = access.get("dataset_id")
    if not dataset_id:
        raise ValueError(f"{source_key} has no dataset_id")

    import cellxgene_census

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and not overwrite:
        print(f"SKIP existing file: {output_path}")
        return

    kwargs: dict[str, Any] = {"to_path": str(output_path)}
    if census_version and census_version != "latest":
        kwargs["census_version"] = census_version
    try:
        cellxgene_census.download_source_h5ad(dataset_id, **kwargs)
    except TypeError:
        cellxgene_census.download_source_h5ad(dataset_id, to_path=str(output_path))


def write_run_log(
    args: argparse.Namespace,
    config_path: Path,
    registry_path: Path,
    selected_keys: list[str],
    started_at: float,
    resolved: dict[str, Any],
) -> Path:
    log_dir = EXPERIMENT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"data_sources_{time.strftime('%Y%m%d_%H%M%S')}.json"
    payload = {
        "started_at_unix": started_at,
        "ended_at_unix": time.time(),
        "runtime_seconds": time.time() - started_at,
        "config_path": str(config_path),
        "registry_path": str(registry_path),
        "selected_sources": selected_keys,
        "args": vars(args),
        "software": software_versions(),
        "resolved": resolved,
    }
    with log_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    return log_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create data-source manifests and optionally download public HCRC datasets."
    )
    parser.add_argument(
        "--config",
        default="configs/data_sources.yaml",
        help="Config YAML relative to hcrc_single_cell_experiments/ or absolute path.",
    )
    parser.add_argument(
        "--source",
        action="append",
        help="Source key to include. May be repeated. Defaults to config selected_sources.",
    )
    parser.add_argument(
        "--resolve-census",
        action="store_true",
        help="Resolve CELLxGENE Census source URIs or collection dataset manifests.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download selected single source H5AD files. Requires --allow-large-download.",
    )
    parser.add_argument(
        "--allow-large-download",
        action="store_true",
        help="Explicitly acknowledge multi-GB downloads.",
    )
    parser.add_argument(
        "--census-version",
        default=None,
        help="CELLxGENE Census version. Defaults to registry default, usually latest.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing files.")
    parser.add_argument(
        "--manifest-json",
        default=None,
        help="Override manifest JSON path relative to experiment root.",
    )
    parser.add_argument(
        "--manifest-tsv",
        default=None,
        help="Override manifest TSV path relative to experiment root.",
    )
    return parser.parse_args()


def main() -> int:
    started_at = time.time()
    args = parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = EXPERIMENT_ROOT / config_path
    config, registry, registry_path = load_config_and_registry(config_path)
    defaults = registry.get("defaults", {}) or {}

    keys = args.source if args.source else selected_source_keys(config, registry)
    missing = [key for key in keys if key not in registry.get("sources", {})]
    if missing:
        raise KeyError(f"Unknown source key(s): {missing}")

    if args.download and not args.allow_large_download:
        raise SystemExit("--download requires --allow-large-download")

    census_version = args.census_version or defaults.get("census_version", "latest")
    sources = registry["sources"]
    records = [manifest_record(key, sources[key]) for key in keys]

    manifest_json = resolve_experiment_path(args.manifest_json or defaults.get("manifest_json"))
    manifest_tsv = resolve_experiment_path(args.manifest_tsv or defaults.get("manifest_tsv"))
    if manifest_json is None:
        manifest_json = EXPERIMENT_ROOT / "metadata" / "data_sources_manifest.json"
    if manifest_tsv is None:
        manifest_tsv = EXPERIMENT_ROOT / "metadata" / "data_sources_manifest.tsv"

    resolved: dict[str, Any] = {}
    if args.resolve_census:
        for key in keys:
            print(f"Resolving CELLxGENE metadata for {key}")
            resolved[key] = resolve_census_metadata(key, sources[key], census_version)

    write_manifest(records, manifest_json, manifest_tsv)

    if args.download:
        for key in keys:
            download_source_h5ad(
                key,
                sources[key],
                census_version=census_version,
                overwrite=args.overwrite,
            )

    log_path = write_run_log(
        args=args,
        config_path=config_path,
        registry_path=registry_path,
        selected_keys=keys,
        started_at=started_at,
        resolved=resolved,
    )

    print(f"Wrote manifest JSON: {manifest_json}")
    print(f"Wrote manifest TSV:  {manifest_tsv}")
    print(f"Wrote run log:       {log_path}")
    if not args.download:
        print("No data downloaded. Add --download --allow-large-download for explicit transfer.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
