"""xarray/Zarr results I/O with provenance metadata."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import platform
import subprocess
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

DEFAULT_PROVENANCE_PACKAGES: tuple[str, ...] = (
    "readsync",
    "torch",
    "numpy",
    "scipy",
    "xarray",
    "zarr",
    "elephant",
    "neo",
    "quantities",
    "pynwb",
    "dandi",
    "matplotlib",
    "pyyaml",
)

REQUIRED_PROVENANCE_ATTRS: tuple[str, ...] = (
    "git_commit",
    "git_dirty",
    "config_hash",
    "package_versions",
    "phase",
    "python_version",
    "created_utc",
)


def _repo_root(start: Path | None = None) -> Path:
    return Path(start) if start is not None else Path(__file__).resolve().parents[2]


def get_git_state(repo_dir: str | Path | None = None) -> tuple[str, bool]:
    """Return ``(commit_sha, is_dirty)`` for the repository, or ``('unknown', False)``."""
    cwd = _repo_root(Path(repo_dir) if repo_dir is not None else None)
    try:
        commit_proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        commit = commit_proc.stdout.strip()
        status_proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        dirty = bool(status_proc.stdout.strip())
        return commit, dirty
    except (OSError, subprocess.SubprocessError):
        return "unknown", False


def collect_package_versions(
    packages: Sequence[str] = DEFAULT_PROVENANCE_PACKAGES,
) -> dict[str, str]:
    """Collect installed distribution versions without importing heavy optional libraries."""
    versions: dict[str, str] = {}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"
    return versions


def hash_canonical_object(obj: Any) -> str:
    """Compute a stable SHA-256 hex digest for a JSON-serializable mapping or config object."""
    if hasattr(obj, "config_hash") and callable(obj.config_hash):
        digest = obj.config_hash()
        if isinstance(digest, str) and digest:
            return digest
    canonical = json.dumps(
        _json_safe(obj, strict_finite=True),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def collect_provenance(
    *,
    phase: str,
    config_hash: str,
    repo_dir: str | Path | None = None,
    packages: Sequence[str] = DEFAULT_PROVENANCE_PACKAGES,
    extra_attrs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build standardized provenance metadata attributes for an ``xarray.Dataset``."""
    if not isinstance(phase, str) or not phase.strip():
        raise ValueError(f"phase must be a non-empty string, got {phase!r}")
    if not isinstance(config_hash, str) or not config_hash.strip():
        raise ValueError(f"config_hash must be a non-empty string, got {config_hash!r}")

    commit, dirty = get_git_state(repo_dir)
    attrs: dict[str, Any] = {
        "git_commit": commit,
        "git_dirty": dirty,
        "config_hash": config_hash,
        "package_versions": collect_package_versions(packages),
        "phase": phase,
        "python_version": platform.python_version(),
        "created_utc": datetime.now(tz=UTC).isoformat(),
    }
    if extra_attrs:
        protected = set(REQUIRED_PROVENANCE_ATTRS)
        for k, v in extra_attrs.items():
            key = str(k)
            if key in protected:
                raise ValueError(
                    f"extra_attrs cannot overwrite required provenance attribute {key!r}"
                )
            attrs[key] = _json_safe(v)
    return attrs


def _json_safe(value: Any, *, strict_finite: bool = False) -> Any:
    """Convert numpy scalars/arrays, sets, and Paths into strict JSON-serializable values."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return _json_safe(value.item(), strict_finite=strict_finite)
    if isinstance(value, float):
        if not math.isfinite(value):
            if strict_finite:
                raise ValueError(f"Non-finite float cannot be canonically serialized: {value!r}")
            return None
        return value
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist(), strict_finite=strict_finite)
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v, strict_finite=strict_finite) for k, v in value.items()}
    if isinstance(value, (set, frozenset)):
        items = [_json_safe(v, strict_finite=strict_finite) for v in value]
        return sorted(items, key=lambda x: json.dumps(x, sort_keys=True))
    if isinstance(value, (list, tuple)):
        return [_json_safe(v, strict_finite=strict_finite) for v in value]
    return value


def _normalize_dataset_for_zarr(ds: xr.Dataset) -> xr.Dataset:
    """Convert object-dtype string arrays to unicode and sanitize attrs for Zarr v3 writes."""
    out = ds.copy(deep=False)
    for name in list(out.data_vars):
        arr = out[name]
        safe_attrs = {str(k): _json_safe(v) for k, v in arr.attrs.items()}
        if arr.dtype == object:
            vals = np.asarray(arr.values)
            if vals.size == 0 or all(isinstance(v, str) for v in vals.flat):
                out[name] = (arr.dims, np.asarray(vals, dtype=str), safe_attrs)
                continue
        out[name] = arr.assign_attrs(safe_attrs) if safe_attrs != dict(arr.attrs) else arr
        if safe_attrs:
            out[name].attrs = safe_attrs
    for name in list(out.coords):
        coord = out.coords[name]
        safe_attrs = {str(k): _json_safe(v) for k, v in coord.attrs.items()}
        if coord.dtype == object:
            vals = np.asarray(coord.values)
            if vals.size == 0 or all(isinstance(v, str) for v in vals.flat):
                out = out.assign_coords(
                    {name: (coord.dims, np.asarray(vals, dtype=str), safe_attrs)}
                )
                continue
        if safe_attrs:
            out.coords[name].attrs = safe_attrs
    out.attrs = {str(k): _json_safe(v) for k, v in out.attrs.items()}
    return out


def save_results_zarr(
    dataset: xr.Dataset,
    path: str | Path,
    *,
    phase: str,
    config_hash: str,
    overwrite: bool = True,
    repo_dir: str | Path | None = None,
    extra_attrs: Mapping[str, Any] | None = None,
) -> Path:
    """Write an ``xarray.Dataset`` to a Zarr store with full provenance attributes."""
    target = Path(path)
    if not overwrite and target.exists():
        raise FileExistsError(f"Zarr store already exists and overwrite=False: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)

    provenance = collect_provenance(
        phase=phase,
        config_hash=config_hash,
        repo_dir=repo_dir,
        extra_attrs=extra_attrs,
    )
    ds_out = _normalize_dataset_for_zarr(dataset)
    merged_attrs = dict(ds_out.attrs)
    merged_attrs.update(provenance)
    ds_out.attrs = merged_attrs

    mode = "w" if overwrite else "w-"
    ds_out.to_zarr(target, mode=mode, consolidated=False)
    return target


def load_results_zarr(
    path: str | Path,
    *,
    load_into_memory: bool = True,
    validate_provenance: bool = True,
) -> xr.Dataset:
    """Read an ``xarray.Dataset`` from a Zarr store and optionally verify provenance attrs."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Zarr store not found: {target}")

    if load_into_memory:
        with xr.open_zarr(target, consolidated=False) as opened:
            ds = opened.load()
    else:
        ds = xr.open_zarr(target, consolidated=False)

    if validate_provenance:
        missing = [k for k in REQUIRED_PROVENANCE_ATTRS if k not in ds.attrs]
        if missing:
            if not load_into_memory:
                ds.close()
            raise ValueError(
                f"Zarr store {target} is missing required provenance attrs: {missing}"
            )
    return ds


__all__ = [
    "DEFAULT_PROVENANCE_PACKAGES",
    "REQUIRED_PROVENANCE_ATTRS",
    "collect_package_versions",
    "collect_provenance",
    "get_git_state",
    "hash_canonical_object",
    "load_results_zarr",
    "save_results_zarr",
]
