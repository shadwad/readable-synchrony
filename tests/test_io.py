"""Tests for provenance-tracked xarray/Zarr results I/O."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from readsync.io import (
    REQUIRED_PROVENANCE_ATTRS,
    collect_package_versions,
    collect_provenance,
    get_git_state,
    hash_canonical_object,
    load_results_zarr,
    save_results_zarr,
)
from readsync.types import load_grid_config, load_realdata_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_provenance_collection_and_zarr_roundtrip(tmp_path: Path) -> None:
    commit, dirty = get_git_state(REPO_ROOT)
    assert isinstance(commit, str) and len(commit) >= 7
    assert isinstance(dirty, bool)

    versions = collect_package_versions(("readsync", "numpy", "xarray", "zarr"))
    assert versions["readsync"] == "0.1.0"
    assert versions["numpy"] != "not-installed"
    assert versions["xarray"] != "not-installed"
    assert versions["zarr"] != "not-installed"

    cfg = load_realdata_config(REPO_ROOT / "config" / "realdata.yaml")
    cfg_hash = hash_canonical_object(cfg)
    assert cfg_hash == cfg.config_hash()
    assert len(cfg_hash) == 64

    ds = xr.Dataset(
        {
            "metric": (
                ("pair",),
                np.array([0.25, 0.75], dtype=np.float64),
                {"unit": "Hz", "source_path": Path("synthetic"), "n_items": np.int64(2)},
            ),
            "label": (("pair",), np.array(["PG", "SG"], dtype=object)),
        },
        coords={
            "pair": ("pair", np.array(["p0", "p1"], dtype=object), {"description": "pair id"}),
        },
        attrs={"custom_note": "roundtrip_check", "tags": {"a", "b"}},
    )

    store_path = tmp_path / "results" / "sample.zarr"
    saved = save_results_zarr(
        ds,
        store_path,
        phase="dev",
        config_hash=cfg_hash,
        repo_dir=REPO_ROOT,
        extra_attrs={"nested": {"count": np.int64(2), "missing_metric": float("nan")}},
    )
    assert saved == store_path
    assert store_path.exists()

    reloaded = load_results_zarr(store_path)
    for key in REQUIRED_PROVENANCE_ATTRS:
        assert key in reloaded.attrs
    assert reloaded.attrs["git_commit"] == commit
    assert reloaded.attrs["config_hash"] == cfg_hash
    assert reloaded.attrs["phase"] == "dev"
    assert reloaded.attrs["custom_note"] == "roundtrip_check"
    assert reloaded.attrs["tags"] == ["a", "b"]
    assert reloaded.attrs["nested"] == {"count": 2, "missing_metric": None}
    assert reloaded.attrs["package_versions"]["readsync"] == "0.1.0"
    assert reloaded["metric"].attrs["source_path"] == "synthetic"
    assert reloaded["metric"].attrs["n_items"] == 2
    assert reloaded.coords["pair"].attrs["description"] == "pair id"
    np.testing.assert_allclose(reloaded["metric"].values, np.array([0.25, 0.75]))
    assert list(reloaded["label"].values) == ["PG", "SG"]

    lazy = load_results_zarr(store_path, load_into_memory=False)
    try:
        np.testing.assert_allclose(lazy["metric"].values, np.array([0.25, 0.75]))
        assert lazy.attrs["phase"] == "dev"
    finally:
        lazy.close()


def test_zarr_overwrite_and_validation_guards(tmp_path: Path) -> None:
    ds = xr.Dataset({"x": (("i",), np.array([1.0, 2.0]))}, coords={"i": [0, 1]})
    store = tmp_path / "guard.zarr"
    cfg_hash = hash_canonical_object({"a": 1})

    save_results_zarr(ds, store, phase="dev", config_hash=cfg_hash)
    with pytest.raises(FileExistsError):
        save_results_zarr(ds, store, phase="dev", config_hash=cfg_hash, overwrite=False)

    save_results_zarr(ds, store, phase="pilot", config_hash=cfg_hash, overwrite=True)
    loaded = load_results_zarr(store)
    assert loaded.attrs["phase"] == "pilot"

    with pytest.raises(FileNotFoundError):
        load_results_zarr(tmp_path / "does_not_exist.zarr")

    raw_store = tmp_path / "no_prov.zarr"
    ds.to_zarr(raw_store, mode="w", consolidated=False)
    with pytest.raises(ValueError, match="missing required provenance attrs"):
        load_results_zarr(raw_store, validate_provenance=True)
    with pytest.raises(ValueError, match="missing required provenance attrs"):
        load_results_zarr(raw_store, load_into_memory=False, validate_provenance=True)
    raw_loaded = load_results_zarr(raw_store, validate_provenance=False)
    np.testing.assert_allclose(raw_loaded["x"].values, np.array([1.0, 2.0]))


def test_provenance_guards_and_canonical_hashing(tmp_path: Path) -> None:
    grid_cfg = load_grid_config(REPO_ROOT / "config" / "grids" / "dev.yaml")
    assert hash_canonical_object(grid_cfg) == grid_cfg.config_hash()

    with pytest.raises(ValueError, match="phase"):
        collect_provenance(phase="", config_hash="a" * 64)
    with pytest.raises(ValueError, match="config_hash"):
        collect_provenance(phase="dev", config_hash="")
    with pytest.raises(ValueError, match="cannot overwrite required provenance"):
        collect_provenance(phase="dev", config_hash="a" * 64, extra_attrs={"git_commit": "spoofed"})

    with pytest.raises(TypeError):
        hash_canonical_object({"bad": object()})
    with pytest.raises(ValueError, match="Non-finite"):
        hash_canonical_object({"bad": float("nan")})

    commit, dirty = get_git_state(tmp_path)
    assert (commit, dirty) == ("unknown", False)
    versions = collect_package_versions(("definitely-not-a-real-package-xyz",))
    assert versions["definitely-not-a-real-package-xyz"] == "not-installed"
