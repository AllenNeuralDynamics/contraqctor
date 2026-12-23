"""Tests for the dataset-level ``Metadata`` slot."""

import copy
import enum
import io
import json
from typing import Any, Literal

import pydantic
import pytest
import rich.console
from aind_behavior_services.rig import Rig
from aind_behavior_services.session import Session
from aind_behavior_services.task import Task

from contraqctor.contract import BaseMetadata, Collection, Dataset, JsonMetadata, Metadata, MetadataFile, Paths
from contraqctor.contract.json import Json
from contraqctor.contract.render import print_contract, to_html


class MyRig(Rig):
    rig_name: Literal["my-rig"] = "my-rig"


class MyTask(Task):
    name: Literal["my-task"] = "my-task"


SESSION = {"subject": "mouse", "version": "0.13.9"}
RIG = {"version": "1.0.0", "computer_name": "pc", "rig_name": "my-rig", "data_directory": "/data"}
TASK = {"name": "my-task", "version": "0.6.4", "task_parameters": {}}


class TypedDataset(Dataset):
    version = "1.0.0"
    metadata = Metadata("behavior/Logs", session=Session, rig=MyRig, task=MyTask)
    other = Json("behavior/other.json")


class RawDataset(Dataset):
    version = "0.6.0"
    metadata = JsonMetadata(
        "behavior/Logs",
        session_path="session_input.json",
        rig_path="rig_input.json",
        task_path="tasklogic_input.json",
    )


def _write(root, files: dict[str, Any]):
    logs = root / "behavior" / "Logs"
    logs.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (logs / name).write_text(content if isinstance(content, str) else json.dumps(content))
    (root / "behavior" / "other.json").write_text("{}")
    return root


@pytest.fixture
def session_root(tmp_path):
    return _write(
        tmp_path,
        {
            "session_output.json": SESSION,
            "session_input.json": SESSION,
            "rig_input.json": RIG,
            "tasklogic_output.json": TASK,
            "tasklogic_input.json": TASK,
        },
    )


def test_typed_models_and_default_fallbacks(session_root):
    ds = TypedDataset(session_root)
    # Runtime mirror of the typing cases (see the report for the assert_type list).
    assert isinstance(ds.metadata, Metadata)
    assert isinstance(ds.metadata.session, MetadataFile)
    assert type(ds.metadata.session.data) is Session
    assert type(ds.metadata.rig.data) is MyRig
    assert type(ds.metadata.task.data) is MyTask
    assert ds.metadata.rig.resolved_path.name == "rig_input.json"  # output missing: fallback
    assert ds.metadata.session.resolved_path.name == "session_output.json"
    assert ds.metadata.session.path_candidates[0].name == "session_output.json"


def test_raw_json_and_paths_by_hand(session_root):
    ds = RawDataset(session_root)
    assert ds.metadata.rig.data == RIG and isinstance(ds.metadata.task.data, dict)
    assert ds.metadata.session.resolved_path.name == "session_input.json"
    assert ds.metadata.rig.model is None and ds.metadata.rig._data_type() is dict
    assert "metadata  JsonMetadata" in _render(ds)


def test_paths_by_hand_accept_paths_with_fallbacks(session_root):
    m = Metadata(
        session_root / "behavior" / "Logs",
        rig_path=Paths("missing.json", "rig_input.json"),
        session=Session,
        rig=MyRig,
        task=MyTask,
    )
    assert m.rig.data.rig_name == "my-rig"


def test_json_is_readable_when_validation_fails(session_root):
    bad = {"rig_name": "my-rig"}
    (session_root / "behavior" / "Logs" / "rig_input.json").write_text(json.dumps(bad))
    rig = TypedDataset(session_root).metadata.rig.load()
    assert rig.has_error and rig.json == bad


def test_json_is_read_once_and_cached(session_root):
    rig = TypedDataset(session_root).metadata.rig.load()
    first = rig.json
    (session_root / "behavior" / "Logs" / "rig_input.json").write_text("{}")
    assert rig.json is first and rig.data.rig_name == "my-rig"  # cached until the next load
    rig.load()  # a reload re-reads the file
    assert rig.json == {} and rig.has_error


def test_json_metadata_data_is_the_dict(session_root):
    raw = RawDataset(session_root).metadata
    assert raw.rig.data == RIG and raw.rig.json is raw.rig.data
    assert isinstance(raw, BaseMetadata) and not isinstance(raw, Metadata)


def _versions_from(metadata: BaseMetadata) -> dict[str, str]:
    """Code typed against the base: works for either kind."""
    return {role: getattr(metadata, role).json["version"] for role in ("session", "rig", "task")}


def test_code_typed_against_base_works_with_either(session_root):
    expected = {"session": "0.13.9", "rig": "1.0.0", "task": "0.6.4"}
    assert _versions_from(TypedDataset(session_root).metadata) == expected
    assert _versions_from(RawDataset(session_root).metadata) == expected


def test_validation_failure_is_a_load_error(session_root):
    (session_root / "behavior" / "Logs" / "rig_input.json").write_text(json.dumps({"rig_name": "my-rig"}))
    ds = TypedDataset(session_root).load_all()
    assert ds.metadata.rig.has_error
    assert [e.data_stream.resolved_name for e in ds.collect_errors()] == ["TypedDataset::metadata::rig"]


def test_task_is_optional(tmp_path):
    _write(tmp_path, {"session_output.json": SESSION, "rig_output.json": RIG})
    ds = TypedDataset(tmp_path).load_all()
    assert ds.metadata.task.optional and ds.metadata.task.is_absent
    assert not ds.metadata.session.optional
    assert ds.collect_errors() == []


def test_walk_and_load_all_include_metadata(session_root):
    ds = TypedDataset(session_root).load_all()
    names = [s.resolved_name for s in ds.walk()]
    assert "TypedDataset::metadata::rig" in names and "TypedDataset::other" in names
    assert ds.metadata.rig.has_data


def test_describe_puts_metadata_in_its_own_section(session_root):
    d = TypedDataset(session_root).load_all().describe()
    assert [c["name"] for c in d["children"]] == ["other"]
    assert d["metadata"]["name"] == "metadata"
    assert [c["name"] for c in d["metadata"]["children"]] == ["session", "rig", "task"]
    rig = d["metadata"]["children"][1]
    assert rig["data_type"].endswith("MyRig") and rig["state"]["status"] == "loaded"
    assert TypedDataset(session_root).metadata.describe()["metadata"] is None  # described on its own


def test_describe_without_metadata(tmp_path):
    class Plain(Dataset):
        other = Json("x.json")

    assert Plain(tmp_path).describe()["metadata"] is None


def test_renders_show_metadata_as_the_first_child(session_root):
    ds = TypedDataset(session_root).load_all()
    buffer = io.StringIO()
    print_contract(ds, console=rich.console.Console(file=buffer, width=200, color_system=None))
    out = buffer.getvalue()
    # ds.metadata is drawn inside the dataset, before its streams.
    assert out.index("TypedDataset  Dataset v1.0.0") < out.index("metadata  Metadata") < out.index("other")
    # A metadata file is shown by the model it loads into.
    assert "rig  MyRig  " in out and "task  MyTask  tasklogic_output.json" in out
    page = to_html(ds.describe())
    assert page.index(">TypedDataset<") < page.index(">metadata<") < page.index(">other<")
    assert '<span class="cqc-type">MyRig</span>' in page
    assert ">ds.metadata.rig<" in page and "<code>behavior/Logs/rig_output.json</code>" in page


def test_clone_and_copy_keep_models_and_paths(session_root):
    a = TypedDataset(session_root)
    b = copy.copy(a)
    assert b.metadata is not a.metadata and b.metadata.rig.model is MyRig
    assert b.metadata.rig.path_candidates == a.metadata.rig.path_candidates
    assert type(b.metadata.task.data) is MyTask


def test_metadata_subclass_may_declare_extra_files(session_root):
    class MoreMetadata(JsonMetadata):
        end = Json("endsession.json")

    (session_root / "behavior" / "Logs" / "endsession.json").write_text('{"ok": true}')
    m = MoreMetadata(session_root / "behavior" / "Logs")
    assert [c.name for c in m] == ["session", "rig", "task", "end"] and m.end.data == {"ok": True}


def test_reserved_and_invalid_arguments():
    with pytest.raises(TypeError, match="collides"):

        class Bad(JsonMetadata):
            rig = Json("x.json")

    with pytest.raises(TypeError, match="pydantic model"):
        Metadata("x", session=Session, rig=dict, task=MyTask)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="use JsonMetadata"):
        Metadata("x", session=Session, rig=None, task=MyTask)  # type: ignore[arg-type]


def test_dataset_declares_at_most_one_metadata():
    with pytest.raises(TypeError, match="more than one metadata"):

        class Two(Dataset):
            a = JsonMetadata("a")
            b = Metadata("b", session=Session, rig=MyRig, task=MyTask)

    class Fine(Collection):  # plain collections are not restricted
        a = JsonMetadata("a")
        b = JsonMetadata("b")


def _render(ds) -> str:
    buffer = io.StringIO()
    print_contract(ds, console=rich.console.Console(file=buffer, width=200, color_system=None))
    return buffer.getvalue()



class _Target(enum.Enum):
    SPEED = "Speed"


class _EnumKeyed(pydantic.BaseModel):
    """A strict model with enum dictionary keys, like VR Foraging's task ``updaters``."""

    model_config = pydantic.ConfigDict(strict=True)
    updaters: dict[_Target, int] = {}


def test_validates_in_json_mode(tmp_path):
    """Enum dictionary keys written as strings load, as they do with ``model_validate_json``."""
    path = tmp_path / "task.json"
    path.write_text(json.dumps({"updaters": {"Speed": 3}}))
    with pytest.raises(pydantic.ValidationError):
        _EnumKeyed.model_validate(json.loads(path.read_text()))  # python mode rejects the string key

    task = MetadataFile(path, model=_EnumKeyed).load()
    assert not task.has_error
    assert task.data.updaters == {_Target.SPEED: 3}
