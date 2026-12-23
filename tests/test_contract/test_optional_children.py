"""Tests for ``optional(stream, include_children=True)``."""

import copy
import pickle

from contraqctor.contract.base import Reader, optional
from contraqctor.contract.collection import Collection, Dataset
from contraqctor.contract.harp import DeviceYmlByFile, HarpDevice
from contraqctor.contract.mux import MapFromPaths
from contraqctor.qc.base import Status
from contraqctor.qc.contract import ContractTestSuite

from .test_harp import harp_dataset  # noqa: F401  (fixture)


class TextFile(Reader[str]):
    def _read(self) -> str:
        return self.resolved_path.read_text()


class Leaf(Collection):
    present = TextFile("present.txt")
    missing = TextFile("missing.txt")


class Middle(Collection):
    leaf = Leaf("leaf")
    missing = TextFile("missing.txt")


class Root(Dataset):
    version = "1.0.0"
    deep = optional(Middle("middle"), include_children=True)
    shallow = optional(Middle("other"))


def _write_tree(root):
    for folder in ("middle", "other"):
        (root / folder / "leaf").mkdir(parents=True)
        (root / folder / "leaf" / "present.txt").write_text("hi")


def test_plain_optional_does_not_reach_children(tmp_path):
    _write_tree(tmp_path)
    ds = Root(tmp_path).load_all()
    assert ds.shallow.optional and not ds.shallow.optional_children
    assert not ds.shallow.missing.optional and not ds.shallow.leaf.missing.optional
    errors = {e.data_stream.resolved_name for e in ds.collect_errors()}
    assert errors == {"Root::shallow::missing", "Root::shallow::leaf::missing"}


def test_nested_collection_children_are_absent(tmp_path):
    _write_tree(tmp_path)
    ds = Root(tmp_path).load_all()
    assert ds.deep.optional and ds.deep.optional_children
    assert ds.deep.missing.optional and ds.deep.leaf.optional and ds.deep.leaf.missing.optional
    assert not ds.deep.missing.optional_children  # inherited optionality, not the flag itself
    assert ds.deep.missing.is_absent and ds.deep.leaf.missing.is_absent
    assert ds.deep.leaf.present.data == "hi"
    assert not any(e.data_stream.resolved_name.startswith("Root::deep") for e in ds.collect_errors())
    walked = {s.resolved_name for s in ds.walk()}
    assert {"Root::deep::missing", "Root::deep::leaf::missing"} <= walked


def test_single_load_is_absent(tmp_path):
    _write_tree(tmp_path)
    ds = Root(tmp_path)
    assert ds.deep.leaf.missing.load().is_absent


def test_flag_survives_clone_copy_and_pickle(tmp_path):
    stream = optional(TextFile("a.txt"), include_children=True)
    assert stream._clone().optional_children and stream._clone().optional
    for ds in (copy.copy(Root(tmp_path)), pickle.loads(pickle.dumps(Root(tmp_path)))):
        assert ds.deep.optional_children and ds.deep.leaf.missing.optional
        assert not ds.shallow.optional_children


def test_describe_reports_flags(tmp_path):
    _write_tree(tmp_path)
    d = Root(tmp_path).load_all().describe()
    deep, shallow = d["children"]
    assert (deep["optional"], deep["optional_children"]) == (True, True)
    assert (shallow["optional"], shallow["optional_children"]) == (True, False)
    missing = next(c for c in deep["children"] if c["name"] == "missing")
    assert (missing["optional"], missing["optional_children"]) == (True, False)
    assert missing["state"]["status"] == "absent"


def test_harp_device_with_partial_registers(harp_dataset):  # noqa: F811
    class Commands(Collection):
        dev = optional(HarpDevice(harp_dataset.name, device_yml_hint=DeviceYmlByFile()), include_children=True)

    c = Commands(harp_dataset.parent).load_all()
    never_logged = c.dev["NeverLogged"]
    assert never_logged.optional and never_logged.is_absent and not never_logged.has_error
    assert c.dev["RawVoltage"].has_data
    assert c.collect_errors() == []
    status = {r["name"]: r["state"]["status"] for r in c.describe()["children"][0]["children"]}
    assert status["NeverLogged"] == "absent" and status["RawVoltage"] == "loaded"
    assert ContractTestSuite(c.collect_errors()).test_has_errors_on_load().status == Status.PASSED


def test_harp_device_without_children_flag_errors(harp_dataset):  # noqa: F811
    dev = optional(HarpDevice(harp_dataset, device_yml_hint=DeviceYmlByFile())).load_all()
    assert dev["NeverLogged"].has_error and not dev["NeverLogged"].optional


def test_map_from_paths_children_inherit(tmp_path):
    (tmp_path / "things").mkdir()
    (tmp_path / "things" / "a.txt").write_text("a")

    class C(Collection):
        things = optional(MapFromPaths("things", factory=TextFile, include=["*.txt"]), include_children=True)

    c = C(tmp_path)
    child = c.things["a"]
    assert child.optional
    (tmp_path / "things" / "a.txt").unlink()
    assert child.load().is_absent
