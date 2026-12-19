"""Tests for ``ContractVersions``."""

import json

import pytest

from contraqctor.contract import ContractVersions, Dataset, JsonMetadata, Paths, UnsupportedVersionError
from contraqctor.contract.json import Json
from contraqctor.contract.versions import release_version


class V04(Dataset):
    version = "0.4.0"
    metadata = JsonMetadata("behavior/Logs", task_path="tasklogic_input.json", session_path="session_input.json")


class V1(Dataset):
    version = "1.0.0"
    metadata = JsonMetadata("behavior/Logs")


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


def test_session_version_is_never_used(tmp_path):
    _session(tmp_path, {"session_output.json": {"version": "0.4.0"}, "session_input.json": {"version": "0.4.0"}})
    assert _versions().infer_version(tmp_path) is None


def test_task_without_version_infers_nothing(tmp_path):
    _session(tmp_path, {"tasklogic_output.json": {"name": "x"}})
    assert _versions().infer_version(tmp_path) is None


def test_explicit_version_skips_inference(tmp_path):
    assert type(_versions().open(tmp_path, version="0.4.1")) is V04


def test_missing_version_uses_latest_with_warning(tmp_path, caplog):
    versions = ContractVersions()
    versions.register(">=1.0.0", V1)  # registered first, but V04 is not the latest
    versions.register(">=0.4,<0.5", V04)
    with caplog.at_level("WARNING", logger="contraqctor.contract"):
        ds = versions.open(tmp_path)
    assert type(ds) is V1
    assert "latest registered contract" in caplog.text and "V1" in caplog.text


def test_missing_version_prefers_explicit_default(tmp_path, caplog):
    with caplog.at_level("WARNING", logger="contraqctor.contract"):
        ds = _versions(default=V04).open(tmp_path)
    assert type(ds) is V04 and "the default" in caplog.text and "V04" in caplog.text


def test_explicit_version_wins_over_default_and_latest(tmp_path):
    _session(tmp_path, {"tasklogic_output.json": {"version": "1.0.0"}})
    assert type(_versions(default=V1).open(tmp_path, version="0.4.3")) is V04


def test_missing_version_with_nothing_registered_raises(tmp_path):
    with pytest.raises(UnsupportedVersionError, match="No contract is registered"):
        ContractVersions().open(tmp_path)


@pytest.mark.parametrize(
    ("specs", "expected"),
    [
        (["<0.4", ">=0.4,<0.5", ">=1,<2", ">=0.6,<0.7"], 2),
        (["<0.4"], 0),
        (["==0.5.*", ">0.5.1"], 1),
        ([">=1", "~=1.2"], 1),
        ([">=1", ">=1.0.0"], 0),  # tie: first registered
    ],
)
def test_latest_is_highest_lower_bound(specs, expected):
    versions = ContractVersions()
    classes = []
    for index, spec in enumerate(specs):
        cls = type(f"D{index}", (Dataset,), {"version": "1.0.0"})
        classes.append(versions.register(spec, cls))
    assert versions.latest is classes[expected]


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
        metadata = JsonMetadata("behavior/Logs", task_path=Paths("a.json", "b.json"))

    _session(tmp_path, {"b.json": {"version": "3.0.0"}})
    versions = ContractVersions()
    versions.register(">=3", Custom)
    assert versions.infer_version(tmp_path) == "3.0.0"


def test_version_read_from_typed_metadata_that_fails_validation(tmp_path):
    from aind_behavior_services.rig import Rig
    from aind_behavior_services.session import Session
    from aind_behavior_services.task import Task

    from contraqctor.contract import Metadata

    class Typed(Dataset):
        metadata = Metadata("behavior/Logs", session=Session, rig=Rig, task=Task)

    _session(tmp_path, {"tasklogic_output.json": {"version": "2.1.0"}})  # not a valid Task
    versions = ContractVersions()
    versions.register(">=2", Typed)
    assert Typed(tmp_path).metadata.task.load().has_error
    assert versions.infer_version(tmp_path) == "2.1.0"


def _best_effort_versions(**kwargs) -> ContractVersions:
    versions = ContractVersions(**kwargs)
    versions.register(">=1", V1)
    versions.register(">=0.4,<0.5", V04)
    versions.register("<0.4", V04, best_effort="no dedicated contract; loaded with the v0.4 contract")
    return versions


def test_best_effort_range_warns_and_is_recorded(tmp_path, caplog):
    with caplog.at_level("WARNING", logger="contraqctor.contract"):
        ds = _best_effort_versions().open(tmp_path, version="0.3.0")
    assert type(ds) is V04 and ds.best_effort == "no dedicated contract; loaded with the v0.4 contract"
    assert "'0.3.0'" in caplog.text and "V04" in caplog.text and "no dedicated contract" in caplog.text
    description = ds.describe()
    assert description["version"] == "0.4.0" and description["best_effort"] == ds.best_effort


def test_exact_range_is_not_best_effort(tmp_path, caplog):
    with caplog.at_level("WARNING", logger="contraqctor.contract"):
        ds = _best_effort_versions().open(tmp_path, version="0.4.1")
    assert ds.best_effort is None and ds.describe()["best_effort"] is None and caplog.records == []
    assert V04(tmp_path).best_effort is None  # instances not opened through a best-effort range


def test_best_effort_shows_in_render(tmp_path):
    import io

    import rich.console

    from contraqctor.contract import print_contract

    buffer = io.StringIO()
    ds = _best_effort_versions().open(tmp_path, version="0.2")
    print_contract(ds, console=rich.console.Console(file=buffer, width=200, color_system=None))
    assert "best effort: no dedicated contract" in buffer.getvalue()


@pytest.mark.parametrize(
    ("version", "expected"),
    [("1.0.0-rc.1", True), ("1.0.0rc1", True), ("1.0.0-alpha+b", True), ("1.0.0", False), ("1.0.0+build.5", False)],
)
def test_is_prerelease(version, expected):
    from contraqctor.contract.versions import is_prerelease

    assert is_prerelease(version) is expected


def test_prerelease_accept_is_silent(caplog):
    with caplog.at_level("WARNING", logger="contraqctor.contract"):
        assert _versions().resolve("1.0.0-rc.1") is V1
    assert caplog.records == []


def test_prerelease_warn(tmp_path, caplog):
    with caplog.at_level("WARNING", logger="contraqctor.contract"):
        ds = _versions(prerelease="warn").open(tmp_path, version="1.2.0-rc.1")
    assert type(ds) is V1 and "'1.2.0-rc.1' is a pre-release" in caplog.text


def test_prerelease_warn_applies_to_inferred_versions(tmp_path, caplog):
    _session(tmp_path, {"tasklogic_output.json": {"version": "1.0.0-beta"}})
    with caplog.at_level("WARNING", logger="contraqctor.contract"):
        assert type(_versions(prerelease="warn").open(tmp_path)) is V1
    assert "pre-release" in caplog.text


def test_prerelease_error():
    with pytest.raises(UnsupportedVersionError, match="pre-release"):
        _versions(prerelease="error").resolve("1.0.0-rc.1")
    assert _versions(prerelease="error").resolve("1.0.0+build") is V1


def test_invalid_prerelease_policy():
    with pytest.raises(ValueError, match="prerelease"):
        ContractVersions(prerelease="maybe")  # type: ignore[arg-type]


def test_describe_a_version():
    from contraqctor.contract import describe_contract

    d = _versions().describe("0.4.2")
    assert d == describe_contract(V04, check_presence=False)
    assert d["name"] == "V04" and d["state"] is None and d["metadata"]["name"] == "metadata"
    with pytest.raises(UnsupportedVersionError):
        _versions().describe("0.5.0")


def test_open_accepts_the_dataset_function_signature(tmp_path):
    dataset = _versions().open
    assert type(dataset(tmp_path, version="0.4.0")) is V04
    assert type(dataset(tmp_path, "1.0.0")) is V1


def test_no_version_warning_names_the_contract(tmp_path, caplog):
    with caplog.at_level("WARNING", logger="contraqctor.contract"):
        _versions().open(tmp_path)
    assert f"the latest registered contract, {V1.__module__}.V1 (v1.0.0)" in caplog.text
