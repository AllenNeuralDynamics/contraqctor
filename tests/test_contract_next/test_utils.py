import json
import types
from pathlib import Path

from contraqctor._contract_next.base import Paths, optional
from contraqctor._contract_next.collection import Collection
from contraqctor._contract_next.mux import MapFromPaths
from contraqctor._contract_next.utils import _to_json, describe_contract

from .test_base import Echo
from .test_collection import Root
from .test_mux import PathEcho, folder  # noqa: F401  # fixture


def test_describe_class_touches_no_disk_and_is_json(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "exists", lambda self: (_ for _ in ()).throw(AssertionError("touched disk")))
    d = describe_contract(Root)
    json.dumps(d)
    assert d["schema_version"] == 1 and d["name"] == "Root" and d["version"] == "1.2.3"
    assert d["state"] is None and d["kind"] == "collection"
    assert [c["name"] for c in d["children"]] == ["inner", "top", "maybe_top"]
    inner = d["children"][0]
    assert inner["path"] == "inner" and inner["description"] == "Inner docs." and inner["type"].endswith(".Inner")
    assert "schema_version" not in inner
    assert [(c["name"], c["optional"]) for c in inner["children"]] == [("a", False), ("maybe", True)]
    top = d["children"][1]
    assert top["children"] is None and top["kind"] == "stream" and top["data_type"] == "builtins.str"
    assert top["aliases"] == [{"name": "old_top", "deprecated": True}, {"name": "also_top", "deprecated": False}]


def test_describe_instance_reports_state(tmp_path):
    (tmp_path / "maybe_top.txt").write_text("x")
    ds = Root(tmp_path).load_all()
    by_name = {c["name"]: c for c in ds.describe()["children"]}
    assert by_name["maybe_top"]["state"]["status"] == "loaded"
    assert by_name["inner"]["children"][1]["state"]["status"] == "absent"
    assert by_name["top"]["state"]["resolved_path"].endswith("top.txt")


def test_describe_unloaded_and_error_status(tmp_path):
    assert Echo(tmp_path / "x").describe()["state"]["status"] == "unloaded"
    d = Echo(tmp_path / "x", fail=True).load().describe()["state"]
    assert d["status"] == "error" and d["error"] == {"type": "RuntimeError", "message": "boom"}


def test_describe_never_loads(tmp_path):
    s = Echo(tmp_path / "x")
    s.describe()
    assert s.calls == 0 and not s.has_data


def test_describe_static_part_is_session_independent(tmp_path):
    def strip(d):
        return {k: (strip_list(v) if k == "children" else v) for k, v in d.items() if k != "state"}

    def strip_list(v):
        return None if v is None else [strip(c) for c in v]

    assert strip(Root(tmp_path / "a").describe()) == strip(Root(tmp_path / "b").describe())


def test_describe_paths_candidates(tmp_path):
    (tmp_path / "old.txt").write_text("o")

    class C(Collection):
        f = Echo(Paths("new.txt", "old.txt"))

    d = C(tmp_path).describe()
    assert d["path"] is None and d["path_candidates"] == []  # root: session folder only in state
    f = d["children"][0]
    assert f["path"] == "new.txt" and f["path_candidates"] == ["new.txt", "old.txt"]
    assert f["state"]["resolved_path"].endswith("old.txt")


def test_describe_sizes_opt_in(tmp_path):
    (tmp_path / "f.txt").write_text("abc")
    assert Echo(tmp_path / "f.txt").describe()["state"]["size_bytes"] is None
    assert Echo(tmp_path / "f.txt").describe(sizes=True)["state"]["size_bytes"] == 3
    assert Echo(tmp_path).describe(sizes=True)["state"]["size_bytes"] is None  # directory


def test_describe_dynamic_lists_children_only_when_loaded(folder):  # noqa: F811
    m = MapFromPaths(folder / "things", factory=PathEcho, include=["*.txt"])
    assert m.describe()["kind"] == "dynamic" and m.describe()["children"] is None and not m.has_data
    m.load()
    assert [c["name"] for c in m.describe()["children"]] == ["a", "b"]


# --- additional coverage ---


def test_describe_check_presence_false_never_touches_resolved_path(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "exists", lambda self: (_ for _ in ()).throw(AssertionError("touched disk")))

    class C(Collection):
        f = Echo(Paths("new.txt", "old.txt"))

    d = C(tmp_path).describe(check_presence=False)
    assert d["state"] is None and d["children"][0]["state"] is None


def test_describe_child_with_parent_reports_its_path(tmp_path):
    d = Root(tmp_path).inner.describe()
    assert d["path"] == "inner" and d["path_candidates"] == ["inner"] and d["schema_version"] == 1
    assert "version" not in d


def test_describe_root_without_path_has_no_resolved_path():
    assert Echo().describe()["state"]["resolved_path"] is None


def test_describe_settings_are_json_safe(tmp_path):
    d = MapFromPaths(tmp_path, factory=PathEcho, include=["*.txt"]).describe()
    assert d["settings"] == {"factory": f"{PathEcho.__module__}.PathEcho", "include": ["*.txt"], "exclude": []}
    assert optional(Echo("a.txt", value="v")).describe()["settings"] == {"value": "v", "fail": False}


def test_to_json_conversions():
    import pydantic

    class M(pydantic.BaseModel):
        x: int = 1

    class Odd:
        def __repr__(self) -> str:
            return "Odd()"

    assert _to_json(None) is None and _to_json(True) is True and _to_json(1.5) == 1.5 and _to_json("s") == "s"
    assert _to_json(json) == "json"
    assert _to_json(Odd) == f"{Odd.__module__}.{Odd.__qualname__}"
    assert _to_json(len) == "builtins.len"
    assert _to_json(M()) == {"type": f"{M.__module__}.{M.__qualname__}", "x": 1}
    assert _to_json((1, [2, Odd()])) == [1, [2, "Odd()"]]
    assert _to_json({"k": (1,)}) == {"k": [1]}
    assert _to_json(Odd()) == "Odd()"
    assert _to_json(types.SimpleNamespace(a=1)) == "namespace(a=1)"
