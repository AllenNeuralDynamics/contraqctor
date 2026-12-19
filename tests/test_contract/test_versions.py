"""Tests for ``ContractVersions``."""

import json

import pytest

from contraqctor.contract import ContractVersions, Dataset, Metadata, Paths, UnsupportedVersionError
from contraqctor.contract.json import Json
from contraqctor.contract.versions import release_version


class V04(Dataset):
    version = "0.4.0"
    metadata = Metadata("behavior/Logs", task_path="tasklogic_input.json", session_path="session_input.json")


class V1(Dataset):
    version = "1.0.0"
    metadata = Metadata("behavior/Logs")


class NoMetadata(Dataset):
    version = "0.1.0"
    thing = Json("thing.json")


def _versions(**kwargs) -> ContractVersions[V04 | V1]:
    versions = ContractVersions[V04 | V1](**kwargs)
    versions.register(">=0.4,<0.5", V04)
    versions.register(">=1.0.0", V1)
    return versions


def _session(root, files):
    logs = root / "behavior" / "Logs"
    logs.mkdir(parents=True)
    for name, content in files.items():
        (logs / name).write_text(json.dumps(content))
    return root


@pytest.mark.parametrize(
    ("version", "expected"),
    [("0.4.0", V04), ("0.4.9", V04), ("1.0.0", V1), ("2.3.1", V1), ("1.0.0-rc.1", V1), ("v1.2.0+build.7", V1)],
)
def test_resolve(version, expected):
    assert _versions().resolve(version) is expected


@pytest.mark.parametrize("version", ["0.5.0", "0.3.9", "0.9.9-rc1"])
def test_unmatched_version_raises(version):
    with pytest.raises(UnsupportedVersionError, match=f"version '{version}'.*'>=0.4,<0.5', '>=1.0.0'"):
        _versions().resolve(version)


def test_prerelease_of_lower_bound_matches():
    assert _versions().resolve("0.4.0-alpha") is V04  # suffix ignored: 0.4.0


def test_not_a_version():
    with pytest.raises(UnsupportedVersionError, match="not a version"):
        _versions().resolve("latest")


def test_release_version_strips_suffixes():
    assert str(release_version("1.2.3-rc.1+abc")) == "1.2.3"


def test_register_validates():
    versions = ContractVersions()
    with pytest.raises(ValueError, match="not a valid version specifier"):
        versions.register("about one", V1)
    with pytest.raises(TypeError, match="Dataset subclass"):
        versions.register(">=1", dict)  # type: ignore[arg-type]
    assert versions.register(">=1", V1) is V1 and versions.entries == ((">=1", V1),)


def test_first_registered_range_wins():
    versions = ContractVersions()
    versions.register(">=1", V1)
    versions.register(">=0", V04)
    assert versions.resolve("1.5") is V1 and versions.resolve("0.1") is V04


def test_open_infers_from_task_output_then_input(tmp_path):
    _session(tmp_path, {"tasklogic_output.json": {"version": "1.1.0"}})
    ds = _versions().open(tmp_path)
    assert type(ds) is V1 and ds.resolved_path == tmp_path


def test_open_infers_from_old_contract_paths(tmp_path):
    _session(tmp_path, {"tasklogic_input.json": {"schema_version": "0.4.2"}})
    assert type(_versions().open(tmp_path)) is V04


def test_open_falls_back_to_session_version(tmp_path):
    _session(tmp_path, {"session_output.json": {"version": "1.0.0"}})
    assert _versions().infer_version(tmp_path) == "1.0.0"


def test_explicit_version_skips_inference(tmp_path):
    assert type(_versions().open(tmp_path, version="0.4.1")) is V04


def test_missing_version_uses_default_or_raises(tmp_path):
    with pytest.raises(UnsupportedVersionError, match="Could not find the version"):
        _versions().open(tmp_path)
    ds = _versions(default=V1).open(tmp_path)
    assert type(ds) is V1


def test_unreadable_task_file_is_skipped(tmp_path):
    (tmp_path / "behavior" / "Logs").mkdir(parents=True)
    (tmp_path / "behavior" / "Logs" / "tasklogic_output.json").write_text("not json")
    assert _versions().infer_version(tmp_path) is None


def test_custom_version_source(tmp_path):
    seen = []

    def version_from(root):
        seen.append(root)
        return "0.4.0"

    versions = _versions(version_from=version_from)
    assert type(versions.open(tmp_path)) is V04 and seen == [tmp_path]


def test_classes_without_metadata_infer_nothing(tmp_path):
    versions = ContractVersions(default=NoMetadata)
    versions.register(">=0", NoMetadata)
    assert versions.infer_version(tmp_path) is None and type(versions.open(tmp_path)) is NoMetadata


def test_paths_fallbacks_are_used_for_inference(tmp_path):
    class Custom(Dataset):
        metadata = Metadata("behavior/Logs", task_path=Paths("a.json", "b.json"))

    _session(tmp_path, {"b.json": {"version": "3.0.0"}})
    versions = ContractVersions()
    versions.register(">=3", Custom)
    assert versions.infer_version(tmp_path) == "3.0.0"
