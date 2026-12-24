"""Tests for the export of QC results to AIND quality_control.json."""

import datetime
import importlib
import json
import sys

import pytest

from contraqctor.qc.export import ALLOW_FAILURE_TAG, SCHEMA_VERSION, to_quality_control, write_quality_control
from contraqctor.qc.results import ResultsFile

BEHAVIOR = {"name": "Behavior", "abbreviation": "behavior"}
CREATED = datetime.datetime(2026, 12, 19, 10, 30, tzinfo=datetime.timezone.utc)


def _entry(test: str, status: str, **kwargs) -> dict:
    entry = {
        "group": "Behavior",
        "suite": "pkg.qc.EventsQc",
        "test": test,
        "stream": {"path": ["Behavior", "Events"], "instance": []},
        "status": status,
        "message": None,
        "description": None,
    }
    entry.update(kwargs)
    return entry


def _results() -> ResultsFile:
    return ResultsFile.model_validate(
        {
            "created": CREATED,
            "contraqctor_version": "0.6.1",
            "contract": None,
            "session": None,
            "rig": None,
            "summary": {"passed": 1, "failed": 1, "warning": 1, "skipped": 1, "error": 1},
            "results": [
                _entry(
                    "test_rate",
                    "passed",
                    description="Event rate is in range.",
                    metrics={"rate": 2.5, "ok": True},
                    artifacts=[
                        {"name": "plot", "codec": "png", "media_type": "image/png", "path": "assets/a.png"},
                        {"name": "other", "codec": "png", "media_type": "image/png", "path": "assets/b.png"},
                    ],
                ),
                _entry("test_gaps", "failed"),
                _entry("test_jitter", "warning"),
                _entry("test_optional", "skipped"),
                _entry(
                    "test_frames",
                    "error",
                    group=None,
                    suite="pkg.qc.CameraQc",
                    stream={"path": ["Cameras", "Frames"], "instance": ["FaceCamera", "Left"]},
                ),
            ],
        }
    )


def _by_name(qc: dict) -> dict:
    return {metric["name"]: metric for metric in qc["metrics"]}


def test_top_level_fields():
    qc = to_quality_control(_results(), modality=BEHAVIOR)
    assert qc["object_type"] == "Quality control"
    assert qc["schema_version"] == SCHEMA_VERSION == "2.4.2"
    assert qc["describedBy"].endswith("aind_data_schema/core/quality_control.py")
    assert qc["default_grouping"] == ["group"]
    assert qc["allow_tag_failures"] == []
    assert qc["key_experimenters"] is None
    assert qc["notes"] is None
    assert qc["status"] is None


def test_skipped_results_are_left_out():
    names = list(_by_name(to_quality_control(_results(), modality=BEHAVIOR)))
    assert names == [
        "EventsQc.test_rate @ Behavior.Events",
        "EventsQc.test_gaps @ Behavior.Events",
        "EventsQc.test_jitter @ Behavior.Events",
        "CameraQc.test_frames @ Cameras.Frames[FaceCamera/Left]",
    ]


def test_metric_mapping():
    metric = _by_name(to_quality_control(_results(), modality=BEHAVIOR))["EventsQc.test_rate @ Behavior.Events"]
    assert metric["object_type"] == "QC metric"
    assert metric["modality"] == BEHAVIOR
    assert metric["stage"] == "Raw data"
    assert metric["value"] == {"rate": 2.5, "ok": True}
    assert metric["description"] == "Event rate is in range."
    assert metric["reference"] == "assets/a.png"
    assert metric["evaluated_assets"] is None
    assert metric["tags"] == {"group": "Behavior", "suite": "pkg.qc.EventsQc"}
    assert metric["status_history"] == [
        {"object_type": "QC status", "evaluator": "contraqctor", "status": "Pass", "timestamp": "2026-12-19T10:30:00Z"}
    ]


def test_statuses_and_tags():
    metrics = _by_name(to_quality_control(_results(), modality=BEHAVIOR, evaluator="me"))
    gaps = metrics["EventsQc.test_gaps @ Behavior.Events"]
    jitter = metrics["EventsQc.test_jitter @ Behavior.Events"]
    frames = metrics["CameraQc.test_frames @ Cameras.Frames[FaceCamera/Left]"]
    assert gaps["status_history"][0]["status"] == "Fail"
    assert gaps["status_history"][0]["evaluator"] == "me"
    assert gaps["value"] == {"status": "failed"}
    assert gaps["reference"] is None
    assert jitter["status_history"][0]["status"] == "Pass"
    assert jitter["tags"] == {"group": "Behavior", "suite": "pkg.qc.EventsQc", "contraqctor_status": "warning"}
    assert frames["status_history"][0]["status"] == "Fail"
    assert frames["tags"] == {"group": "ungrouped", "suite": "pkg.qc.CameraQc"}


def test_output_is_json_serializable(tmp_path):
    path = tmp_path / "out" / "quality_control.json"
    write_quality_control(_results(), path, modality=BEHAVIOR)
    assert json.loads(path.read_text(encoding="utf-8")) == to_quality_control(_results(), modality=BEHAVIOR)


def test_references_point_into_the_results_folder(tmp_path):
    path = tmp_path / "out" / "quality_control.json"
    write_quality_control(_results(), path, modality=BEHAVIOR, results_folder=tmp_path / "out" / "raw_qc")
    metrics = _by_name(json.loads(path.read_text(encoding="utf-8")))
    assert metrics["EventsQc.test_rate @ Behavior.Events"]["reference"] == "raw_qc/assets/a.png"
    assert metrics["EventsQc.test_gaps @ Behavior.Events"]["reference"] is None


def test_references_from_inside_the_results_folder(tmp_path):
    path = tmp_path / "raw_qc" / "quality_control.json"
    write_quality_control(_results(), path, modality=BEHAVIOR, results_folder=tmp_path / "raw_qc")
    metrics = _by_name(json.loads(path.read_text(encoding="utf-8")))
    assert metrics["EventsQc.test_rate @ Behavior.Events"]["reference"] == "assets/a.png"


def test_reference_prefix():
    metrics = _by_name(to_quality_control(_results(), modality=BEHAVIOR, reference_prefix="../raw_qc"))
    assert metrics["EventsQc.test_rate @ Behavior.Events"]["reference"] == "../raw_qc/assets/a.png"


def test_allow_failures():
    document = to_quality_control(_results(), modality=BEHAVIOR, allow_failures=True)
    key, value = ALLOW_FAILURE_TAG
    assert document["allow_tag_failures"] == [f"{key}:{value}"]
    assert all(metric["tags"][key] == value for metric in document["metrics"])
    assert to_quality_control(_results(), modality=BEHAVIOR)["allow_tag_failures"] == []


def test_import_without_aind_data_schema_or_pyarrow(monkeypatch):
    import contraqctor.qc

    for name in list(sys.modules):
        if name.startswith(("contraqctor.qc.export", "contraqctor.qc.results")):
            monkeypatch.delitem(sys.modules, name)
    for attr in ("export", "results"):
        monkeypatch.setattr(contraqctor.qc, attr, getattr(contraqctor.qc, attr, None), raising=False)
    for name in ("aind_data_schema", "aind_data_schema_models", "pyarrow", "pyarrow.parquet"):
        monkeypatch.setitem(sys.modules, name, None)
    module = importlib.import_module("contraqctor.qc.export")
    results = importlib.import_module("contraqctor.qc.results").ResultsFile.model_validate(_results().model_dump())
    assert len(module.to_quality_control(results, modality=BEHAVIOR)["metrics"]) == 4


def test_validates_with_aind_data_schema():
    pytest.importorskip("aind_data_schema")
    from aind_data_schema.core.quality_control import QualityControl
    from aind_data_schema_models.modalities import Modality

    modality = Modality.BEHAVIOR.model_dump(mode="json")
    qc = QualityControl.model_validate(to_quality_control(_results(), modality=modality))
    assert len(qc.metrics) == 4
    assert qc.status["group:Behavior"] == "Fail"
    assert qc.status["contraqctor_status:warning"] == "Pass"


def test_allow_failures_passes_with_aind_data_schema():
    pytest.importorskip("aind_data_schema")
    from aind_data_schema.core.quality_control import QualityControl
    from aind_data_schema_models.modalities import Modality

    modality = Modality.BEHAVIOR.model_dump(mode="json")
    qc = QualityControl.model_validate(to_quality_control(_results(), modality=modality, allow_failures=True))
    assert qc.evaluate_status() == "Pass"
