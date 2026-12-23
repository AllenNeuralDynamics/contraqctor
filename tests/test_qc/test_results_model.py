"""Tests for the QC results format models and their JSON Schema."""

import datetime
import json
from importlib import resources

import pytest
from pydantic import ValidationError

from contraqctor.qc.base import Status
from contraqctor.qc.results import (
    ASSETS_FOLDER,
    FORMAT_VERSION,
    RESULTS_FILE,
    RESULTS_FOLDER,
    Artifact,
    ContractRef,
    ErrorInfo,
    MetricSpec,
    ResultEntry,
    ResultsFile,
    StreamRef,
    Summary,
    json_schema,
)

SUITE = "contraqctor.qc.harp.HarpLicketySplitTestSuite"


def _entry(**kwargs) -> ResultEntry:
    """Build a ResultEntry with sensible defaults, overridden by kwargs."""
    values = dict(
        group="behavior",
        suite=SUITE,
        test="test_lick_duration",
        stream=None,
        status="passed",
        message=None,
        description=None,
    )
    values.update(kwargs)
    return ResultEntry(**values)


def test_constants():
    """The format constants have their agreed values."""
    assert FORMAT_VERSION == 1
    assert RESULTS_FOLDER == "contraqctor_qc"
    assert RESULTS_FILE == "results.json"
    assert ASSETS_FOLDER == "assets"


def test_key_with_stream():
    """A result with a stream is keyed by the stream path."""
    entry = _entry(stream=StreamRef(path=["behavior", "harp_lickometer"]))
    assert entry.key == "HarpLicketySplitTestSuite.test_lick_duration @ behavior.harp_lickometer"


def test_key_dynamic():
    """A result for an instance of a dynamic collection ends its path with [*]."""
    entry = _entry(stream=StreamRef(path=["behavior_videos"], instance=["FaceCamera"]))
    assert entry.key == "HarpLicketySplitTestSuite.test_lick_duration @ behavior_videos[*]"


def test_key_without_stream():
    """A result without a stream is keyed by its group, or 'ungrouped'."""
    assert _entry(group=None).key == "HarpLicketySplitTestSuite.test_lick_duration @ ungrouped"
    assert _entry(group="behavior").key == "HarpLicketySplitTestSuite.test_lick_duration @ behavior"


def test_statuses_match_status_enum():
    """Every Status serializes to an accepted status value."""
    for status in Status:
        assert _entry(status=str(status)).status == str(status)
    with pytest.raises(ValidationError):
        _entry(status="unknown")


def _results_file(**kwargs) -> ResultsFile:
    """Build a fully populated ResultsFile, overridden by kwargs."""
    values = dict(
        created=datetime.datetime(2026, 12, 19, 12, 30, tzinfo=datetime.timezone.utc),
        contraqctor_version="0.6.1",
        contract=ContractRef(name="VrForaging", version="1.2.3"),
        session={"subject": "123456", "experiment": "x"},
        rig=None,
        summary=Summary(passed=1, error=1),
        results=[
            _entry(
                stream=StreamRef(path=["behavior", "harp_lickometer"]),
                message="ok",
                description="Checks lick durations.",
                metrics={"mean": 0.5, "count": 3, "ok": True, "missing": None},
                metric_specs={"mean": MetricSpec(unit="s", min=0.0, max=1.0)},
                tables={"licks": [{"t": 0.1, "d": 0.05}]},
                artifacts=[Artifact(name="hist", codec="figure", media_type="image/png", path="assets/hist.png")],
                data={"nested": [1, 2, 3]},
            ),
            _entry(
                group=None,
                status="error",
                error=ErrorInfo(type="ValueError", message="boom", traceback="Traceback..."),
            ),
        ],
    )
    values.update(kwargs)
    return ResultsFile(**values)


def test_round_trip():
    """A ResultsFile survives a JSON dump and validation unchanged."""
    original = _results_file()
    restored = ResultsFile.model_validate_json(original.model_dump_json())
    assert restored == original
    assert restored.format_version == 1


def test_key_is_serialized():
    """Each result's key is written to the JSON."""
    dumped = json.loads(_results_file().model_dump_json())
    assert [entry["key"] for entry in dumped["results"]] == [
        "HarpLicketySplitTestSuite.test_lick_duration @ behavior.harp_lickometer",
        "HarpLicketySplitTestSuite.test_lick_duration @ ungrouped",
    ]


def test_input_key_is_ignored():
    """A key in the input is ignored; the key is recomputed from the other fields."""
    raw = json.loads(_results_file().model_dump_json())
    raw["results"][0]["key"] = "something else"
    restored = ResultsFile.model_validate(raw)
    assert restored == _results_file()
    assert restored.results[0].key == "HarpLicketySplitTestSuite.test_lick_duration @ behavior.harp_lickometer"


def test_created_must_be_timezone_aware():
    """A naive creation datetime is rejected."""
    with pytest.raises(ValidationError):
        _results_file(created=datetime.datetime(2026, 12, 19, 12, 30))


def test_created_is_normalized_to_utc():
    """An aware creation datetime is stored in UTC."""
    tz = datetime.timezone(datetime.timedelta(hours=-8))
    results = _results_file(created=datetime.datetime(2026, 12, 19, 4, 30, tzinfo=tz))
    assert results.created.utcoffset() == datetime.timedelta(0)
    assert results.created == datetime.datetime(2026, 12, 19, 12, 30, tzinfo=datetime.timezone.utc)


def test_committed_schema_is_current():
    """The shipped results.schema.json matches the models."""
    text = resources.files("contraqctor.qc.results").joinpath("results.schema.json").read_text(encoding="utf-8")
    schema = json.loads(text)
    assert schema == json_schema()
    assert "key" in schema["$defs"]["ResultEntry"]["properties"]
    assert "key" in schema["$defs"]["ResultEntry"]["required"]
