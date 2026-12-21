"""Tests for writing QC results as a results folder."""

import importlib.util
import json
import logging
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest
import upath
from aind_behavior_services.rig import Rig
from aind_behavior_services.session import Session

from contraqctor.contract import Dataset, JsonMetadata
from contraqctor.qc._context_extensions import ContextExportableObj
from contraqctor.qc.base import Result, Runner, Status, Suite
from contraqctor.qc.results import (
    ASSETS_FOLDER,
    RESULTS_FILE,
    RESULTS_FOLDER,
    Codec,
    CodecRegistry,
    ResultsFile,
    to_results_file,
    write_results,
)
from contraqctor.qc.results._writer import _as_path, _remove_tree

FIXTURES = Path(__file__).parent / "fixtures"


def _figure():
    fig = plt.figure(figsize=(0.8, 0.8), dpi=10)
    fig.add_axes((0, 0, 1, 1)).axis("off")
    return fig


class OutputsSuite(Suite):
    def test_figure_table_metrics(self):
        return self.pass_test(
            {"mean": 0.5, "count": 3},
            "ok",
            context={"asset": ContextExportableObj(_figure()), "rows": [{"a": 1, "b": "x"}]},
        )


class ErrorSuite(Suite):
    def test_raises(self):
        raise ValueError("boom")


def _load(folder: Path) -> ResultsFile:
    return ResultsFile.model_validate_json((folder / RESULTS_FILE).read_text(encoding="utf-8"))


def test_writes_folder_and_round_trips(tmp_path):
    results = Runner().add_suite(OutputsSuite(), "Group A").run_all()
    out = write_results(results, tmp_path)
    assert out == tmp_path
    loaded = _load(out)
    assert loaded.summary.passed == 1
    assert loaded.contraqctor_version
    (entry,) = loaded.results
    assert entry.group == "Group A"
    assert entry.suite == f"{OutputsSuite.__module__}.{OutputsSuite.__qualname__}"
    assert entry.metrics == {"mean": 0.5, "count": 3}
    assert entry.tables == {"rows": [{"a": 1, "b": "x"}]}
    (artifact,) = entry.artifacts
    assert artifact.name == "asset"
    assert artifact.media_type == "image/png"
    assert artifact.path.startswith(f"{ASSETS_FOLDER}/")
    assert (out / artifact.path).is_file()


SESSION = {"subject": "mouse", "version": "0.13.9", "date": "2026-01-01T00:00:00Z", "subclass_only": 1}
RIG = {"version": "1.0.0", "computer_name": "pc", "rig_name": "my-rig", "subclass_only": 2}


class MetaDataset(Dataset):
    version = "1.2.3"
    metadata = JsonMetadata("logs", session_path="session.json", rig_path="rig.json")


def _meta_dataset(root: Path, session=SESSION, rig=RIG) -> MetaDataset:
    (root / "logs").mkdir(parents=True)
    if session is not None:
        (root / "logs" / "session.json").write_text(json.dumps(session))
    if rig is not None:
        (root / "logs" / "rig.json").write_text(json.dumps(rig))
    return MetaDataset(root)


def test_session_and_rig_base_dump_and_fallback(tmp_path):
    ds = _meta_dataset(tmp_path / "data")
    out = to_results_file({None: []}, dataset=ds)
    assert out.contract is not None
    assert out.contract.name == "MetaDataset" and out.contract.version == "1.2.3"
    assert out.session == Session.model_validate(SESSION).model_dump(mode="json")
    assert "subclass_only" not in out.session
    assert out.rig == {k: RIG[k] for k in Rig.model_fields if k in RIG}
    assert "data_directory" not in out.rig and "subclass_only" not in out.rig


def test_missing_metadata_files_are_none(tmp_path):
    ds = _meta_dataset(tmp_path / "data", session=None, rig=None)
    out = to_results_file([], dataset=ds)
    assert out.contract is not None
    assert out.session is None and out.rig is None


def test_no_dataset(tmp_path):
    out = to_results_file([])
    assert out.contract is None and out.session is None and out.rig is None


def test_error_result_has_traceback(tmp_path):
    loaded = _load(write_results(Runner().add_suite(ErrorSuite()).run_all(), tmp_path))
    (entry,) = loaded.results
    assert entry.status == "error"
    assert entry.group is None
    assert entry.error is not None
    assert entry.error.type == "ValueError"
    assert entry.error.message == "boom"
    assert entry.error.traceback
    assert loaded.summary.error == 1


def _asset_result() -> Result:
    return Result(
        status=Status.PASSED,
        result=None,
        test_name="test_x[1]",
        suite_name="S",
        context=ContextExportableObj.as_context(_figure()),
    )


def test_artifact_names_sanitized_and_unique(tmp_path):
    out = write_results([_asset_result(), _asset_result()], tmp_path)
    loaded = _load(out)
    paths = [a.path for r in loaded.results for a in r.artifacts]
    assert len(paths) == 2 and len(set(paths)) == 2
    for path in paths:
        name = path.split("/")[-1]
        assert re.match(r"^[A-Za-z0-9._-]+$", name)
        assert (out / path).is_file()
    assert paths[0] == f"{ASSETS_FOLDER}/ungrouped.test_x_1_.asset.png"
    assert paths[1] == f"{ASSETS_FOLDER}/ungrouped.test_x_1_.asset-2.png"


class _BrokenCodec(Codec):
    name = "broken"
    media_type = "application/octet-stream"
    extension = ".bin"

    def can_encode(self, obj):
        return True

    def encode(self, obj, path):
        raise RuntimeError("cannot encode")

    def decode(self, path):
        raise NotImplementedError


def test_failing_codec_is_skipped(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        out = write_results([_asset_result()], tmp_path, registry=CodecRegistry([_BrokenCodec()]))
    (entry,) = _load(out).results
    assert entry.artifacts == []
    assert "cannot encode" in caplog.text or "broken" in caplog.text


def test_no_codec_is_skipped(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        out = write_results([_asset_result()], tmp_path, registry=CodecRegistry([]))
    (entry,) = _load(out).results
    assert entry.artifacts == []
    assert caplog.records


def test_to_results_file_without_assets_dir_writes_nothing(tmp_path):
    out = to_results_file([_asset_result()])
    assert out.results[0].artifacts == []


def test_writes_flat_into_given_folder(tmp_path):
    folder = tmp_path / "output" / "my_asset"
    out = write_results([_asset_result()], folder)
    assert out == folder
    assert sorted(p.name for p in folder.iterdir()) == [ASSETS_FOLDER, RESULTS_FILE]
    assert not (folder / RESULTS_FOLDER).exists()
    (entry,) = _load(folder).results
    assert entry.artifacts[0].path.startswith(f"{ASSETS_FOLDER}/")
    assert (folder / entry.artifacts[0].path).is_file()


def test_explicit_contraqctor_qc_folder_inside_asset(tmp_path):
    out = write_results([], str(tmp_path / "asset" / RESULTS_FOLDER))
    assert out == tmp_path / "asset" / RESULTS_FOLDER
    assert (out / RESULTS_FILE).is_file()
    assert not (out / RESULTS_FOLDER).exists()


def test_rewrite_clears_old_assets(tmp_path):
    out = write_results([_asset_result()], tmp_path)
    stale = out / ASSETS_FOLDER / "nested" / "stale.png"
    stale.parent.mkdir()
    stale.write_bytes(b"x")
    write_results([], str(tmp_path))
    assert not stale.exists()
    assert (out / ASSETS_FOLDER).is_dir()
    assert list((out / ASSETS_FOLDER).iterdir()) == []
    assert _load(out).results == []


def test_writes_to_memory_upath():
    folder = upath.UPath("memory://qc/s1")
    out = write_results([_asset_result()], folder)
    assert isinstance(out, upath.UPath)
    loaded = ResultsFile.model_validate_json(out.joinpath(RESULTS_FILE).read_text())
    (entry,) = loaded.results
    assert out.joinpath(entry.artifacts[0].path).exists()


def test_writes_twice_to_same_memory_upath():
    folder = upath.UPath("memory://qc/twice")
    write_results([_asset_result()], folder)
    out = write_results([_asset_result(), _asset_result()], folder)
    loaded = ResultsFile.model_validate_json(out.joinpath(RESULTS_FILE).read_text())
    assert len(loaded.results) == 2
    paths = sorted(entry.artifacts[0].path for entry in loaded.results)
    assert len(set(paths)) == 2
    assert all(out.joinpath(path).exists() for path in paths)
    assert len(list(out.joinpath(ASSETS_FOLDER).iterdir())) == 2


def test_url_string_becomes_upath():
    out = write_results([], "memory://qc/from-string")
    assert isinstance(out, upath.UPath)
    assert out.joinpath(RESULTS_FILE).exists()
    assert isinstance(_as_path("memory://qc/x"), upath.UPath)


def test_url_string_without_upath_raises(monkeypatch):
    monkeypatch.setitem(sys.modules, "upath", None)
    with pytest.raises(ValueError, match="universal-pathlib"):
        _as_path("s3://bucket/session")
    assert isinstance(_as_path("plain/folder"), Path)


class _FakeDir:
    """A folder whose ``rmdir`` raises, like an object store prefix or a locked folder."""

    def __init__(self, error):
        self.error = error
        self.children = []

    def is_dir(self):
        return True

    def iterdir(self):
        return iter(self.children)

    def rmdir(self):
        raise self.error


@pytest.mark.parametrize("error", [FileNotFoundError("gone"), NotADirectoryError("prefix")])
def test_remove_tree_ignores_missing_folder_on_rmdir(error, caplog):
    with caplog.at_level(logging.WARNING):
        _remove_tree(_FakeDir(error))
    assert not caplog.records


def test_remove_tree_warns_on_permission_error(caplog):
    with caplog.at_level(logging.WARNING):
        _remove_tree(_FakeDir(PermissionError("locked")))
    assert "locked" in caplog.text


def test_write_succeeds_when_assets_folder_cannot_be_removed(tmp_path, monkeypatch, caplog):
    write_results([_asset_result()], tmp_path)

    def refuse(self):
        raise PermissionError("in use")

    monkeypatch.setattr(Path, "rmdir", refuse)
    with caplog.at_level(logging.WARNING):
        out = write_results([_asset_result()], tmp_path)
    (entry,) = _load(out).results
    assert (out / entry.artifacts[0].path).is_file()
    assert "in use" in caplog.text


def test_write_succeeds_when_old_assets_cannot_be_deleted(tmp_path, monkeypatch, caplog):
    # An object store whose credentials may write but not delete: the old artifacts stay, the new ones replace them.
    write_results([_asset_result()], tmp_path)

    def refuse(self, missing_ok=False):
        raise PermissionError("no s3:DeleteObject")

    monkeypatch.setattr(Path, "unlink", refuse)
    with caplog.at_level(logging.WARNING):
        out = write_results([_asset_result()], tmp_path)
    (entry,) = _load(out).results
    assert (out / entry.artifacts[0].path).is_file()
    assert "no s3:DeleteObject" in caplog.text


def _example_module():
    spec = importlib.util.spec_from_file_location(
        "generate_contraqctor_qc_example", FIXTURES / "generate_contraqctor_qc_example.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _comparable(results_file: ResultsFile) -> dict:
    dumped = results_file.model_dump(mode="json", exclude={"created", "contraqctor_version"})
    for entry in dumped["results"]:
        if entry["error"] is not None:
            entry["error"]["traceback"] = bool(entry["error"]["traceback"])
    return dumped


def test_example_fixture_regenerates(tmp_path):
    out = _example_module().generate(tmp_path)
    regenerated = _load(out)
    committed = _load(FIXTURES / "contraqctor_qc_example")
    assert _comparable(regenerated) == _comparable(committed)
    statuses = {r.status for r in regenerated.results}
    assert statuses == {"passed", "failed", "warning", "skipped", "error"}
    for entry in committed.results:
        for artifact in entry.artifacts:
            assert (FIXTURES / "contraqctor_qc_example" / artifact.path).is_file()


def test_example_fixture_covers_instances_and_no_stream():
    committed = _load(FIXTURES / "contraqctor_qc_example")
    instanced = [entry for entry in committed.results if entry.stream is not None and entry.stream.instance]
    assert sorted(entry.stream.instance[0] for entry in instanced) == ["FaceCamera", "SideCamera"]
    assert len({entry.key for entry in instanced}) == 1
    assert all(entry.key.endswith("[*]") for entry in instanced)
    assert any(entry.stream is None for entry in committed.results)


def test_example_fixture_has_no_machine_paths():
    text = (FIXTURES / "contraqctor_qc_example" / RESULTS_FILE).read_text(encoding="utf-8")
    assert not re.search(r"[A-Za-z]:\\\\|/home/|/Users/|/tmp/|\\\\Users\\\\|Temp", text)


class _RaisingMetadata:
    @property
    def session(self):
        raise RuntimeError("session property failed")

    @property
    def rig(self):
        raise RuntimeError("rig property failed")


class _RaisingMetadataDataset:
    version = "0.0.1"
    metadata = _RaisingMetadata()


def test_metadata_property_that_raises_gives_none():
    out = to_results_file([], dataset=_RaisingMetadataDataset())
    assert out.contract is not None
    assert out.session is None and out.rig is None


class _RaisingFindCodec(_BrokenCodec):
    name = "raising-find"

    def can_encode(self, obj):
        raise RuntimeError("cannot check")


def test_codec_whose_can_encode_raises_is_skipped(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        out = write_results([_asset_result()], tmp_path, registry=CodecRegistry([_RaisingFindCodec()]))
    (entry,) = _load(out).results
    assert entry.artifacts == []
    assert "cannot check" in caplog.text


def test_assets_file_is_replaced_by_folder(tmp_path):
    (tmp_path / ASSETS_FOLDER).write_bytes(b"not a folder")
    out = write_results([_asset_result()], tmp_path)
    assert (out / ASSETS_FOLDER).is_dir()
    (entry,) = _load(out).results
    assert (out / entry.artifacts[0].path).is_file()
