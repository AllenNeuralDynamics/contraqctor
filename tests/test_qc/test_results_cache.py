"""Tests for the Parquet cache of QC results."""

import datetime
import importlib
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from contraqctor.qc.results import (
    CACHE_FORMAT_VERSION,
    RESULTS_FILE,
    RESULTS_FOLDER,
    ResultsFile,
    append_to_cache,
    build_cache,
    cache_rows,
    compact_cache,
    read_manifest,
)

TABLES = ("sessions", "results", "metrics")
UTC = datetime.timezone.utc


def _results_file(created: datetime.datetime, *, session=None, rig=None, contract=True) -> ResultsFile:
    return ResultsFile.model_validate(
        {
            "created": created,
            "contraqctor_version": "0.6.1",
            "contract": {"name": "MyDataset", "version": "1.0.0"} if contract else None,
            "session": session,
            "rig": rig,
            "summary": {"passed": 1, "failed": 1},
            "results": [
                {
                    "group": "Behavior",
                    "suite": "pkg.qc.EventsQc",
                    "test": "test_events",
                    "stream": {"path": ["Behavior", "Events"], "instance": ["a", "b"]},
                    "status": "passed",
                    "message": "ok",
                    "description": None,
                    "metrics": {"rate": 2.5, "ok": True, "missing": None},
                    "metric_specs": {"rate": {"unit": "Hz", "min": 1.0, "max": 5.0}},
                    "artifacts": [{"name": "plot", "codec": "png", "media_type": "image/png", "path": "assets/p.png"}],
                },
                {
                    "group": None,
                    "suite": "pkg.qc.OtherQc",
                    "test": "test_other",
                    "stream": None,
                    "status": "failed",
                    "message": None,
                    "description": None,
                },
            ],
        }
    )


SESSION = {
    "subject": "123456",
    "session_name": "123456_2026-01-01",
    "date": "2026-01-01T12:00:00Z",
    "experimenter": ["Ada Example", "Bo Sample"],
}
RIG = {"rig_name": "rig-1", "computer_name": "PC-1"}
T0 = datetime.datetime(2026, 1, 1, 13, 0, tzinfo=UTC)
T1 = datetime.datetime(2026, 1, 2, 13, 0, tzinfo=UTC)
Z0, Z1 = "2026-01-01T13:00:00Z", "2026-01-02T13:00:00Z"


def _read_table(cache: Path, table: str) -> pa.Table:
    paths = read_manifest(cache)["tables"][table]
    return pa.concat_tables([pq.read_table(cache / p) for p in paths])


def test_cache_rows_keys_and_values():
    rows = cache_rows(_results_file(T0, session=SESSION, rig=RIG), session_id="s1", asset_name="a1", location="loc")
    assert set(rows) == set(TABLES)
    (session,) = rows["sessions"]
    run_id = f"s1@{Z0}"
    assert session["run_id"] == run_id
    assert session["session_id"] == "s1"
    assert session["asset_name"] == "a1"
    assert session["location"] == "loc"
    assert session["contract_name"] == "MyDataset"
    assert session["contract_version"] == "1.0.0"
    assert (session["passed"], session["failed"], session["warning"]) == (1, 1, 0)
    assert session["subject_id"] == "123456"
    assert session["session_name"] == "123456_2026-01-01"
    assert session["session_date"] == datetime.datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    assert (session["rig_name"], session["computer_name"]) == ("rig-1", "PC-1")
    assert session["experimenter"] == ["Ada Example", "Bo Sample"]

    first, second = rows["results"]
    assert first["key"] == "EventsQc.test_events @ Behavior.Events[*]"
    assert first["stream_path"] == "Behavior.Events"
    assert first["instance"] == "a/b"
    assert first["artifact_count"] == 1
    assert second["stream_path"] is None
    assert second["instance"] == ""
    assert second["group"] is None
    assert second["artifact_count"] == 0

    metrics = {row["name"]: row for row in rows["metrics"]}
    assert len(rows["metrics"]) == 3
    assert metrics["ok"]["value"] == 1.0
    assert metrics["missing"]["value"] is None
    assert metrics["rate"]["value"] == 2.5
    assert (metrics["rate"]["unit"], metrics["rate"]["min"], metrics["rate"]["max"]) == ("Hz", 1.0, 5.0)
    assert metrics["ok"]["unit"] is None
    assert metrics["rate"]["instance"] == "a/b"
    assert all(row["run_id"] == run_id for row in rows["metrics"] + rows["results"])


def test_cache_rows_missing_metadata_is_null():
    rows = cache_rows(_results_file(T0, contract=False), session_id="s1", asset_name="a1", location="loc")
    (session,) = rows["sessions"]
    for column in ("contract_name", "contract_version", "subject_id", "session_name", "session_date", "experimenter"):
        assert session[column] is None
    assert session["rig_name"] is None and session["computer_name"] is None


def test_append_twice_writes_two_parts_and_manifest(tmp_path):
    cache = tmp_path / "cache"
    first = append_to_cache(cache, [(_results_file(T0, session=SESSION), "s1", "a1", "loc1")])
    second = append_to_cache(
        cache,
        [(_results_file(T0), "s2", "a2", "loc2"), (_results_file(T1), "s3", "a3", "loc3")],
    )
    assert first != second and first.startswith("part-")
    manifest = read_manifest(cache)
    assert manifest["format_version"] == CACHE_FORMAT_VERSION
    datetime.datetime.fromisoformat(manifest["updated"])
    for table in TABLES:
        assert manifest["tables"][table] == [f"{table}/{first}.parquet", f"{table}/{second}.parquet"]
        assert len(list((cache / table).glob("*.parquet"))) == 2
    assert _read_table(cache, "results").num_rows == 6
    assert _read_table(cache, "metrics").num_rows == 9
    sessions = _read_table(cache, "sessions")
    assert sessions.num_rows == 3
    assert sessions.schema.field("created").type == pa.timestamp("us", tz="UTC")
    assert sessions.schema.field("passed").type == pa.int32()
    assert sessions.schema.field("session_date").type == pa.timestamp("us", tz="UTC")
    assert _read_table(cache, "metrics").schema.field("value").type == pa.float64()
    assert sessions.schema.field("experimenter").type == pa.list_(pa.string())


@pytest.mark.parametrize(
    ("experimenter", "expected"),
    [
        (["Ada Example", "Bo Sample"], ["Ada Example", "Bo Sample"]),
        ("Ada Example", ["Ada Example"]),
        (" Ada Example ", ["Ada Example"]),
        (["Ada Example", "", "  ", None], ["Ada Example"]),
        ([], None),
        ("", None),
        (None, None),
        (42, None),
    ],
)
def test_experimenter_is_a_list_of_names_or_null(experimenter, expected):
    session = {**SESSION, "experimenter": experimenter}
    rows = cache_rows(_results_file(T0, session=session), session_id="s1", asset_name="a1", location="loc")
    assert rows["sessions"][0]["experimenter"] == expected


def test_compact_reads_parts_without_experimenter_as_null(tmp_path):
    append_to_cache(tmp_path, [(_results_file(T0, session=SESSION), "s1", "a1", "loc")])
    append_to_cache(tmp_path, [(_results_file(T0, session=SESSION), "s2", "a2", "loc")])
    # rewrite the first sessions part as a part written before the experimenter column existed
    old = tmp_path / read_manifest(tmp_path)["tables"]["sessions"][0]
    table = pq.read_table(old)
    pq.write_table(table.drop_columns(["experimenter"]), old)
    compact_cache(tmp_path)
    sessions = {row["session_id"]: row["experimenter"] for row in _read_table(tmp_path, "sessions").to_pylist()}
    assert sessions == {"s1": None, "s2": ["Ada Example", "Bo Sample"]}


def test_empty_append_keeps_types(tmp_path):
    append_to_cache(tmp_path, [])
    table = _read_table(tmp_path, "sessions")
    assert table.num_rows == 0
    assert table.schema.field("contract_name").type == pa.string()


def test_read_manifest_absent(tmp_path):
    manifest = read_manifest(tmp_path)
    assert manifest["format_version"] == 1
    assert manifest["tables"] == {table: [] for table in TABLES}


def test_manifest_unknown_keys_preserved(tmp_path):
    (tmp_path / "manifest.json").write_text(
        json.dumps({"format_version": 1, "tables": {"sessions": []}, "owner": "me"}), encoding="utf-8"
    )
    append_to_cache(tmp_path, [(_results_file(T0), "s1", "a1", "loc")])
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["owner"] == "me"
    assert len(manifest["tables"]["metrics"]) == 1


def test_manifest_unknown_format_version_raises(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"format_version": 2, "tables": {}}), encoding="utf-8")
    with pytest.raises(ValueError):
        read_manifest(tmp_path)
    with pytest.raises(ValueError):
        append_to_cache(tmp_path, [])


def test_compact_keeps_latest_run_per_session(tmp_path):
    append_to_cache(tmp_path, [(_results_file(T1), "s1", "a1", "loc"), (_results_file(T0), "s2", "a2", "loc")])
    append_to_cache(tmp_path, [(_results_file(T0), "s1", "a1", "loc")])
    old_parts = {p for table in TABLES for p in read_manifest(tmp_path)["tables"][table]}
    compact_cache(tmp_path)
    manifest = read_manifest(tmp_path)
    for table in TABLES:
        assert len(manifest["tables"][table]) == 1
    assert all((tmp_path / p).exists() for p in old_parts)
    assert {item["path"] for item in manifest["retired"]} == old_parts
    sessions = _read_table(tmp_path, "sessions").to_pylist()
    run_ids = {row["session_id"]: row["run_id"] for row in sessions}
    assert len(sessions) == 2
    assert run_ids == {"s1": f"s1@{Z1}", "s2": f"s2@{Z0}"}
    results = _read_table(tmp_path, "results").to_pylist()
    assert len(results) == 4
    assert {row["run_id"] for row in results} == set(run_ids.values())
    assert _read_table(tmp_path, "metrics").num_rows == 6


def test_compact_drops_duplicate_runs(tmp_path):
    entry = (_results_file(T0), "s1", "a1", "loc")
    append_to_cache(tmp_path, [entry])
    append_to_cache(tmp_path, [entry])
    compact_cache(tmp_path)
    assert _read_table(tmp_path, "sessions").num_rows == 1
    assert _read_table(tmp_path, "results").num_rows == 2


def test_compact_writes_parts_sorted_by_session_in_row_groups(tmp_path, monkeypatch):
    cache_module = importlib.import_module("contraqctor.qc.results._cache")
    monkeypatch.setattr(cache_module, "ROW_GROUP_SIZE", 4)
    sessions = [f"s{i:02d}" for i in range(12)]
    append_to_cache(tmp_path, [(_results_file(T0), s, f"a-{s}", "loc") for s in sessions[::2]])
    append_to_cache(tmp_path, [(_results_file(T1), s, f"a-{s}", "loc") for s in reversed(sessions)])
    compact_cache(tmp_path)
    for table in TABLES:
        (part,) = read_manifest(tmp_path)["tables"][table]
        parquet = pq.ParquetFile(tmp_path / part)
        assert parquet.metadata.num_row_groups > 1
        assert all(parquet.metadata.row_group(i).num_rows <= 4 for i in range(parquet.metadata.num_row_groups))
        ids = parquet.read().column("session_id").to_pylist()
        assert ids == sorted(ids)
        assert set(ids) == set(sessions)


def test_appended_parts_are_sorted_by_session(tmp_path):
    append_to_cache(tmp_path, [(_results_file(T0), s, "a", "loc") for s in ("s3", "s1", "s2")])
    for table in TABLES:
        ids = _read_table(tmp_path, table).column("session_id").to_pylist()
        assert ids == sorted(ids)


def _write_flat(root: Path, results: ResultsFile) -> Path:
    """Write a results folder in the runner layout, ``<output>/<asset>/results.json``."""
    root.mkdir(parents=True)
    (root / RESULTS_FILE).write_text(results.model_dump_json(), encoding="utf-8")
    return root


def _write_folder(parent: Path, results: ResultsFile) -> Path:
    """Write a results folder in the older nested layout, ``<parent>/contraqctor_qc``."""
    return _write_flat(parent / RESULTS_FOLDER, results)


def test_build_cache_flat_layout(tmp_path):
    output = tmp_path / "output"
    one = _write_flat(output / "asset_one", _results_file(T0, session=SESSION))
    _write_flat(output / "asset_two", _results_file(T1))
    build_cache([one, str(output / "asset_two")], tmp_path / "cache")
    sessions = {row["asset_name"]: row for row in _read_table(tmp_path / "cache", "sessions").to_pylist()}
    assert set(sessions) == {"asset_one", "asset_two"}
    assert sessions["asset_one"]["session_id"] == "asset_one"
    assert sessions["asset_one"]["location"] == "asset_one"
    assert sessions["asset_two"]["location"] == "asset_two"


def test_build_cache_flat_folder_named_logs_is_its_own_asset(tmp_path):
    folder = _write_flat(tmp_path / "asset" / "behavior" / "Logs", _results_file(T0))
    build_cache([folder], tmp_path / "cache")
    (session,) = _read_table(tmp_path / "cache", "sessions").to_pylist()
    assert session["asset_name"] == "Logs"
    assert session["location"] == "Logs"


def test_build_cache_mixes_flat_and_old_layouts(tmp_path):
    flat = _write_flat(tmp_path / "output" / "asset_one", _results_file(T0))
    _write_folder(tmp_path / "data" / "asset_two", _results_file(T1))
    build_cache([flat, tmp_path / "data" / "asset_two"], tmp_path / "cache")
    sessions = {row["asset_name"]: row["location"] for row in _read_table(tmp_path / "cache", "sessions").to_pylist()}
    assert sessions == {"asset_one": "asset_one", "asset_two": "asset_two/contraqctor_qc"}


def test_build_cache_over_two_old_layout_folders(tmp_path):
    named = _write_folder(tmp_path / "asset_one", _results_file(T0, session=SESSION))
    _write_folder(tmp_path / "asset_two", _results_file(T1))
    build_cache([named, str(tmp_path / "asset_two")], tmp_path / "cache")
    sessions = {row["asset_name"]: row for row in _read_table(tmp_path / "cache", "sessions").to_pylist()}
    assert set(sessions) == {"asset_one", "asset_two"}
    assert sessions["asset_one"]["session_id"] == "asset_one"
    assert sessions["asset_two"]["session_id"] == "asset_two"
    assert sessions["asset_one"]["location"] == "asset_one/contraqctor_qc"
    assert sessions["asset_two"]["location"] == "asset_two/contraqctor_qc"
    assert _read_table(tmp_path / "cache", "results").num_rows == 4


@pytest.mark.parametrize(("behavior", "logs"), [("behavior", "Logs"), ("Behavior", "logs")])
def test_build_cache_rig_layout_gives_asset_name(tmp_path, behavior, logs):
    folder = _write_folder(tmp_path / "123456_2026-01-01" / behavior / logs, _results_file(T0, session=SESSION))
    build_cache([folder], tmp_path / "cache")
    (session,) = _read_table(tmp_path / "cache", "sessions").to_pylist()
    assert session["asset_name"] == "123456_2026-01-01"
    assert session["session_id"] == "123456_2026-01-01"
    assert session["location"] == "123456_2026-01-01/contraqctor_qc"


def test_build_cache_logs_outside_behavior_is_its_own_asset(tmp_path):
    folder = _write_folder(tmp_path / "asset" / "other" / "Logs", _results_file(T0))
    build_cache([folder], tmp_path / "cache")
    (session,) = _read_table(tmp_path / "cache", "sessions").to_pylist()
    assert session["asset_name"] == "Logs"


def test_error_run_and_later_run_share_session_id(tmp_path):
    asset = tmp_path / "123456_2026-01-01" / "behavior" / "Logs"
    _write_folder(asset, _results_file(T0))
    build_cache([asset], tmp_path / "cache")
    (asset / RESULTS_FOLDER / RESULTS_FILE).write_text(
        _results_file(T1, session=SESSION).model_dump_json(), encoding="utf-8"
    )
    build_cache([asset], tmp_path / "cache")
    sessions = _read_table(tmp_path / "cache", "sessions").to_pylist()
    assert {row["session_id"] for row in sessions} == {"123456_2026-01-01"}
    compact_cache(tmp_path / "cache")
    (kept,) = _read_table(tmp_path / "cache", "sessions").to_pylist()
    assert kept["run_id"] == f"123456_2026-01-01@{Z1}"
    assert kept["session_name"] == SESSION["session_name"]


def test_build_cache_custom_session_id_and_location(tmp_path):
    folder = _write_folder(tmp_path / "asset_one", _results_file(T0, session=SESSION))
    seen = {}

    def session_id(results, asset_name):
        seen["session_id"] = (results.created, asset_name)
        return results.session["session_name"]

    def location(asset_name, qc_folder):
        seen["location"] = (asset_name, qc_folder)
        return f"s3://bucket/{asset_name}"

    build_cache([folder], tmp_path / "cache", session_id=session_id, location=location)
    (session,) = _read_table(tmp_path / "cache", "sessions").to_pylist()
    assert session["session_id"] == SESSION["session_name"]
    assert session["location"] == "s3://bucket/asset_one"
    assert seen == {"session_id": (T0, "asset_one"), "location": ("asset_one", folder)}


def test_run_id_uses_created_as_written(tmp_path):
    created = datetime.datetime(2026, 1, 1, 13, 0, 0, 123456, tzinfo=UTC)
    results = _results_file(created)
    rows = cache_rows(results, session_id="s1", asset_name="a1", location="loc")
    run_id = rows["sessions"][0]["run_id"]
    assert run_id.split("@")[1] == json.loads(results.model_dump_json())["created"]
    assert run_id.endswith("Z")


def test_naive_session_date_is_null():
    session = {**SESSION, "date": "2026-01-01T12:00:00"}
    rows = cache_rows(_results_file(T0, session=session), session_id="s1", asset_name="a1", location="loc")
    assert rows["sessions"][0]["session_date"] is None
    offset = {**SESSION, "date": "2026-01-01T14:00:00+02:00"}
    rows = cache_rows(_results_file(T0, session=offset), session_id="s1", asset_name="a1", location="loc")
    assert rows["sessions"][0]["session_date"] == datetime.datetime(2026, 1, 1, 12, 0, tzinfo=UTC)


def test_read_manifest_retired_defaults_to_empty(tmp_path):
    assert read_manifest(tmp_path)["retired"] == []
    (tmp_path / "manifest.json").write_text(json.dumps({"format_version": 1, "tables": {}}), encoding="utf-8")
    assert read_manifest(tmp_path)["retired"] == []


def test_compact_retires_then_deletes_old_parts(tmp_path):
    append_to_cache(tmp_path, [(_results_file(T0), "s1", "a1", "loc")])
    append_to_cache(tmp_path, [(_results_file(T1), "s1", "a1", "loc")])
    first_parts = {p for table in TABLES for p in read_manifest(tmp_path)["tables"][table]}
    compact_cache(tmp_path)
    manifest = read_manifest(tmp_path)
    retired = {item["path"]: item["retired"] for item in manifest["retired"]}
    assert set(retired) == first_parts
    assert all(datetime.datetime.fromisoformat(stamp).tzinfo is not None for stamp in retired.values())
    assert all((tmp_path / p).exists() for p in first_parts)

    first_merged = {p for table in TABLES for p in manifest["tables"][table]}
    compact_cache(tmp_path)
    assert all((tmp_path / p).exists() for p in first_parts | first_merged)

    second_merged = {p for table in TABLES for p in read_manifest(tmp_path)["tables"][table]}
    compact_cache(tmp_path, retire_after=datetime.timedelta(0))
    manifest = read_manifest(tmp_path)
    assert not any((tmp_path / p).exists() for p in first_parts | first_merged)
    assert {item["path"] for item in manifest["retired"]} == second_merged
    assert all((tmp_path / p).exists() for p in second_merged)
    for table in TABLES:
        (part,) = manifest["tables"][table]
        assert (tmp_path / part).exists()
    assert _read_table(tmp_path, "sessions").num_rows == 1


def test_import_without_pyarrow(monkeypatch, tmp_path):
    import contraqctor.qc

    monkeypatch.setattr(contraqctor.qc, "results", contraqctor.qc.results)
    for name in list(sys.modules):
        if name == "contraqctor.qc.results" or name.startswith("contraqctor.qc.results."):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", None)
    module = importlib.import_module("contraqctor.qc.results")
    rows = module.cache_rows(_results_file(T0), session_id="s", asset_name="a", location="l")
    assert len(rows["results"]) == 2
    cache = tmp_path / "cache"
    for call in (
        lambda: module.append_to_cache(cache, []),
        lambda: module.build_cache([tmp_path / "missing"], cache),
        lambda: module.compact_cache(cache),
    ):
        with pytest.raises(ImportError, match=r"pip install contraqctor\[cache\]"):
            call()
    assert not cache.exists()
