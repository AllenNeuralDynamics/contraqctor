import copy
import pickle
from typing import Sequence

import pytest

from contraqctor.contract.base import Reader, implicit_loading, optional
from contraqctor.contract.collection import Collection, DynamicCollection
from contraqctor.contract.mux import MapFromPaths


class PathEcho(Reader[str]):
    def _read(self) -> str:
        return self.resolved_path.read_text()


@pytest.fixture
def folder(tmp_path):
    d = tmp_path / "things"
    d.mkdir()
    for n in ("b.txt", "a.txt", "skip.log"):
        (d / n).write_text(n)
    return tmp_path


def test_discovers_sorted_and_typed(folder):
    m = MapFromPaths(folder / "things", factory=PathEcho, include=["*.txt"])
    assert [s.name for s in m] == ["a", "b"]
    assert m["a"].data == "a.txt" and m["a"].parent is m
    assert m["a"].resolved_name == "things::a"


def test_exclude(folder):
    m = MapFromPaths(folder / "things", factory=PathEcho, exclude=["*.log", "b.*"])
    assert [s.name for s in m] == ["a"]


def test_factory_lambda(folder):
    m = MapFromPaths(folder / "things", factory=lambda p: PathEcho(p, description="d"), include=["a.*"])
    assert m["a"].description == "d"


def test_relative_root_resolves_once(folder, monkeypatch):  # Review Focus 3
    class C(Collection):
        things = MapFromPaths("things", factory=PathEcho, include=["*.txt"])

    monkeypatch.chdir(folder.parent)
    c = C(folder.name)
    assert c.things["a"].data == "a.txt"


def test_missing_directory_is_captured_error(tmp_path):  # Review Focus 4
    class C(Collection):
        things = MapFromPaths("nope", factory=PathEcho)

    c = C(tmp_path)
    assert list(c.things) == [] and c.things.has_error
    assert [e.data_stream for e in c.load_all().collect_errors()] == [c.things]
    with pytest.raises(FileNotFoundError):
        c.things.data


def test_missing_directory_optional_is_absent(tmp_path):
    class C(Collection):
        things = optional(MapFromPaths("nope", factory=PathEcho))

    c = C(tmp_path)
    assert list(c.things) == [] and c.things.is_absent and not c.things.has_error
    assert c.load_all().collect_errors() == []


def test_empty_match_is_empty_collection(folder):  # Review Focus 4
    m = MapFromPaths(folder / "things", factory=PathEcho, include=["*.zzz"])
    assert list(m) == [] and m.has_data and not m.has_error


def test_duplicate_stems_error(folder):
    (folder / "things" / "a.csv").write_text("x")
    assert MapFromPaths(folder / "things", factory=PathEcho).load().has_error


def test_getitem_unknown_raises(folder):
    with pytest.raises(KeyError):
        MapFromPaths(folder / "things", factory=PathEcho)["zzz"]


def test_walk_and_load_all_descend(folder):
    class C(Collection):
        things = MapFromPaths("things", factory=PathEcho, include=["*.txt"])

    c = C(folder).load_all()
    assert [s.name for s in c.walk()] == ["things", "a", "b"] and c.things["b"].has_data


def test_clone_forgets_children(folder):
    m = MapFromPaths(folder / "things", factory=PathEcho).load()
    assert not m._clone().has_data


def test_dynamic_collection_duplicate_names_is_error():
    class Dup(DynamicCollection[PathEcho]):
        def _read(self):
            return [PathEcho(name="x"), PathEcho(name="x")]

    assert Dup().load().has_error


# --- attribute access (Review Focus 2) ---


class Named(DynamicCollection[PathEcho]):
    names: Sequence[str] = ()

    def _read(self):
        return [PathEcho(name=n) for n in self.names]


def test_attribute_form_of_child_names():
    m = Named(names=["FaceCamera", "OlfactometerExtension1", "AnalogData", "a"])
    assert m.face_camera is m["FaceCamera"] and m.olfactometer_extension1 is m["OlfactometerExtension1"]
    assert m.analog_data is m["AnalogData"] and m.a is m["a"]
    assert {"face_camera", "analog_data", "a"} <= set(dir(m))


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("FaceCamera", "face_camera"),
        ("RGBArray", "rgb_array"),
        ("OlfactometerExtension1", "olfactometer_extension1"),
        ("DIPort0", "di_port0"),
        ("IOPort2State", "io_port2_state"),
        ("Camera2Left", "camera2_left"),
        ("DO0Toggle", "do0_toggle"),
        ("Behavior_34", "behavior_34"),
        ("Camera-2", "camera_2"),
    ],
)
def test_attribute_form_rules(name, expected):
    from contraqctor.contract.collection import _attribute_form

    assert _attribute_form(name) == expected


def test_attribute_unknown_raises_attribute_error():
    m = Named(names=["a"])
    with pytest.raises(AttributeError):
        m.nope
    assert not hasattr(m, "nope")


def test_private_names_do_not_load():
    m = Named(names=["a"])
    with pytest.raises(AttributeError):
        m._ipython_canary_method_should_not_exist_
    assert not m.has_data
    copy.copy(m)
    copy.deepcopy(m)
    pickle.loads(pickle.dumps(m))  # no recursion
    assert not m.has_data


def test_member_and_non_identifier_names_are_bracket_only():
    m = Named(names=["load", "2nd", "class"])
    assert m.load is not m["load"] and callable(m.load)
    assert isinstance(m["2nd"], PathEcho) and isinstance(m["class"], PathEcho)
    assert "2nd" not in dir(m) and "class" not in dir(m)


def test_attribute_form_collision_is_load_error():
    assert Named(names=["FaceCamera", "face_camera"]).load().has_error


def test_unloaded_dynamic_collection_without_implicit_loading_has_no_children(folder):
    class C(Collection):
        things = MapFromPaths("things", factory=PathEcho, include=["*.txt"])

    c = C(folder)
    with implicit_loading(False):
        assert [s.name for s in c.walk()] == ["things"] and c.collect_errors() == []
        assert not c.things.has_data and not c.things.has_error
        c.load_all()  # explicit: still loads
        assert [s.name for s in c.walk()] == ["things", "a", "b"]
