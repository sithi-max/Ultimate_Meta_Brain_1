from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from umb.features.common import FEATURE_COLUMNS, FEATURE_VERSION  # noqa: E402
from umb.registry.registry import ModelRegistry, build_metadata  # noqa: E402


class DummyModel:
    def __init__(self, name: str):
        self.name = name


def test_registry_saves_and_validates_metadata(tmp_path: Path) -> None:
    registry = ModelRegistry(root=tmp_path / "models")
    name = "test_model"
    meta = build_metadata(
        name=name,
        version="1.0.0",
        dataset_version="ds_v1",
        metrics={"auc": 0.9},
        calibration={"ece": 0.05},
        feature_columns=FEATURE_COLUMNS,
    )
    registry.save_model(name=name, version="1.0.0", model=DummyModel(name), metadata=meta, stage="staging")
    registry.promote(name)
    model, loaded_meta = registry.load_model(name, stage="production")
    assert loaded_meta["feature_version"] == FEATURE_VERSION
    assert set(loaded_meta["feature_columns"]) == set(FEATURE_COLUMNS)
    assert model.name == name


def test_feature_mismatch_raises(tmp_path: Path) -> None:
    registry = ModelRegistry(root=tmp_path / "models")
    bad_meta = build_metadata(
        name="bad",
        version="0.1.0",
        dataset_version="ds_v1",
        metrics={},
        calibration={},
        feature_columns=["foo", "bar"],
    )
    registry.save_model(name="bad", version="0.1.0", model=DummyModel("bad"), metadata=bad_meta, stage="production")
    with pytest.raises(ValueError):
        registry.load_model("bad", stage="production")


def test_rollback_reverts_to_previous(tmp_path: Path) -> None:
    registry = ModelRegistry(root=tmp_path / "models")
    # v1
    meta1 = build_metadata(
        name="model",
        version="1.0.0",
        dataset_version="ds_v1",
        metrics={"auc": 0.7},
        calibration={},
        feature_columns=FEATURE_COLUMNS,
    )
    registry.save_model("model", "1.0.0", DummyModel("v1"), meta1, stage="staging")
    registry.promote("model")
    # v2
    meta2 = build_metadata(
        name="model",
        version="1.1.0",
        dataset_version="ds_v2",
        metrics={"auc": 0.8},
        calibration={},
        feature_columns=FEATURE_COLUMNS,
    )
    registry.save_model("model", "1.1.0", DummyModel("v2"), meta2, stage="staging")
    registry.promote("model")
    # rollback to v1
    registry.rollback("model")
    model, meta = registry.load_model("model", stage="production")
    assert model.name == "v1"
    assert meta["version"] == "1.0.0"
