import copy
import logging
import pickle
from pathlib import Path

import pytest

from contraqctor._contract_next.base import (
    AbsentStreamError,
    Paths,
    Reader,
    implicit_loading,
    local_file,
    optional,
)


class Echo(Reader[str]):
    value: str = "x"
    fail: bool = False

    def __post_init__(self) -> None:
        self.calls = 0  # not a field: a plain attribute

    def _read(self) -> str:
        self.calls += 1
        if self.fail:
            raise RuntimeError("boom")
        return self.value


def test_name_precedence():
    assert Echo("a/b.txt", name="n").name == "n"
    s = Echo("a/b.txt")
    s._default_name = "attr"
    assert s.name == "attr"
    assert Echo("a/b.txt").name == "b"
    assert Echo().name == "Echo"


def test_name_rejects_separator():
    with pytest.raises(ValueError):
        Echo(name="a::b")


def test_resolved_path_joins_parent(tmp_path):
    parent, child = Echo(tmp_path / "root"), Echo("sub/file.txt")
    child._set_parent(parent)
    assert child.resolved_path == tmp_path / "root" / "sub" / "file.txt"
    assert child.path == Path("sub/file.txt")


def test_resolved_path_inherits_when_none(tmp_path):
    parent, child = Echo(tmp_path), Echo()
    child._set_parent(parent)
    assert child.resolved_path == tmp_path


def test_resolved_path_without_any_path_raises():
    with pytest.raises(ValueError):
        Echo().resolved_path


def test_path_object_is_kept_not_converted():
    class FakePath:  # stands in for a remote path object
        def __init__(self, s):
            self.s = s

        def __truediv__(self, other):
            return FakePath(f"{self.s}/{other}")

        def __fspath__(self):
            return self.s

        def exists(self):
            return True

        def joinpath(self, *a):
            return self

        def open(self, *a, **k):
            raise NotImplementedError

    assert isinstance(Echo(FakePath("s3://b/k")).resolved_path, FakePath)


def test_resolved_name_uses_separator():
    parent, child = Echo(name="p"), Echo(name="c")
    child._set_parent(parent)
    assert child.resolved_name == "p::c"


def test_exists(tmp_path):
    assert Echo(tmp_path).exists() and not Echo(tmp_path / "nope").exists()
    assert Echo().exists()  # no path of its own


def test_data_is_lazy_and_cached():
    s = Echo()
    assert not s.has_data
    assert s.data == "x" and s.data == "x" and s.calls == 1


def test_error_is_captured_and_reraised_on_data():
    s = Echo(fail=True).load()
    assert s.has_error and not s.has_data
    with pytest.raises(RuntimeError):
        s.data
    assert [e.data_stream for e in s.collect_errors()] == [s]


def test_read_is_uncached_and_raises():
    s = Echo()
    s.read()
    s.read()
    assert s.calls == 2 and not s.has_data
    with pytest.raises(RuntimeError):
        Echo(fail=True).read()


def test_implicit_loading_disabled():
    with implicit_loading(False), pytest.raises(ValueError):
        Echo().data


def test_clear():
    s = Echo().load()
    assert s.clear() is s and not s.has_data


def test_load_all_strict_raises():
    with pytest.raises(RuntimeError):
        Echo(fail=True).load_all(strict=True)


def test_leaf_iterates_and_walks_empty():
    assert list(Echo()) == [] and list(Echo().walk()) == []


def test_clone_drops_data_and_parent_keeps_settings():
    parent = Echo(name="p")
    s = Echo("f.txt", value="v").load()
    s._set_parent(parent)
    c = s._clone()
    assert c is not s and not c.has_data and c.parent is None and c.value == "v" and c.path == s.path


def test_local_file_yields_same_path(tmp_path):
    f = tmp_path / "a.bin"
    f.write_bytes(b"1")
    with local_file(f) as local:
        assert Path(local) == f


# --- optional as a tag (Review Focus 6) ---


def test_optional_returns_same_object_and_tags():
    e = Echo("x")
    assert optional(e) is e and e.optional and not Echo("y").optional
    assert optional(Echo("z"))._clone().optional


def test_optional_absent_is_not_an_error(tmp_path):
    s = optional(Echo(tmp_path / "nope.txt")).load()
    assert s.is_absent and not s.has_data and not s.has_error and s.calls == 0
    with pytest.raises(AbsentStreamError):
        s.data
    assert s.collect_errors() == [] and s.load_all(strict=True) is s


def test_optional_present_reads(tmp_path):
    (tmp_path / "f.txt").write_text("x")
    s = optional(Echo(tmp_path / "f.txt")).load()
    assert not s.is_absent and s.data == "x"


def test_absence_kept_until_reload(tmp_path):
    s = optional(Echo(tmp_path / "late.txt")).load()
    assert s.is_absent
    (tmp_path / "late.txt").write_text("x")
    with pytest.raises(AbsentStreamError):
        s.data  # implicit access never retries
    s.load()
    assert not s.is_absent and s.has_data  # explicit load re-decides


def test_non_optional_does_not_check_exists(tmp_path):
    s = Echo(tmp_path / "nope.txt").load()  # Echo ignores the file
    assert s.has_data and not s.is_absent


# --- Paths ---


def test_paths_primary_wins(tmp_path):
    (tmp_path / "new.txt").write_text("n")
    (tmp_path / "old.txt").write_text("o")
    s = Echo(Paths(tmp_path / "new.txt", tmp_path / "old.txt"))
    assert s.resolved_path == tmp_path / "new.txt" and s.path == tmp_path / "new.txt"
    assert s.path_candidates == (tmp_path / "new.txt", tmp_path / "old.txt")


def test_paths_fallback_used_and_warned(tmp_path, caplog):
    (tmp_path / "old.txt").write_text("o")
    s = Echo(Paths(tmp_path / "new.txt", tmp_path / "old.txt"))
    with caplog.at_level(logging.WARNING, logger="contraqctor.contract"):
        assert s.resolved_path == tmp_path / "old.txt"
    assert "old.txt" in caplog.text and s.exists()


def test_paths_none_exist_uses_primary(tmp_path):
    s = Echo(Paths(tmp_path / "new.txt", tmp_path / "old.txt"))
    assert s.resolved_path == tmp_path / "new.txt" and not s.exists()


def test_paths_choice_cached_until_clear_or_load(tmp_path):
    (tmp_path / "old.txt").write_text("o")
    s = Echo(Paths(tmp_path / "new.txt", tmp_path / "old.txt"))
    assert s.resolved_path.name == "old.txt"
    (tmp_path / "new.txt").write_text("n")
    assert s.resolved_path.name == "old.txt"
    s.clear()
    assert s.resolved_path.name == "new.txt"
    (tmp_path / "new.txt").unlink()
    s.load()
    assert s.resolved_path.name == "old.txt"


def test_paths_missing_file_error_lists_candidates(tmp_path):
    class FileEcho(Echo):
        def _read(self):
            return self.resolved_path.read_text()

    s = FileEcho(Paths(tmp_path / "new.txt", tmp_path / "old.txt")).load()
    msg = str(s.collect_errors()[0].exception)
    assert isinstance(s.collect_errors()[0].exception, FileNotFoundError) and "new.txt" in msg and "old.txt" in msg


def test_paths_relative_to_parent(tmp_path):
    (tmp_path / "old.txt").write_text("o")
    parent, child = Echo(tmp_path), Echo(Paths("new.txt", "old.txt"))
    child._set_parent(parent)
    assert child.resolved_path == tmp_path / "old.txt"


def test_paths_rejects_bare_tuple():
    with pytest.raises(TypeError):
        Echo(("a.txt", "b.txt"))


def test_no_disk_access_in_init(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "exists", lambda self: (_ for _ in ()).throw(AssertionError("touched disk")))
    optional(Echo(Paths(tmp_path / "a", tmp_path / "b")))


def test_default_hooks():
    assert Echo()._describe_details() == {} and Echo()._data_type() is str


# --- Reader: settings are fields ---


def test_settings_come_from_fields():
    e = Echo("p.txt", value="v", fail=True, name="n", description="d")
    assert e._settings() == {"value": "v", "fail": True}
    assert (e.path, e.name, e.description) == (Path("p.txt"), "n", "d")


def test_clone_keeps_path_candidates():
    e = Echo(Paths("new.txt", "old.txt"))
    assert e._clone().path_candidates == (Path("new.txt"), Path("old.txt"))


def test_settings_are_keyword_only():
    with pytest.raises(TypeError):
        Echo("p.txt", "v")


def test_clone_keeps_settings_and_tag_with_fresh_state(tmp_path):
    e = optional(Echo("p.txt", value="v")).load()
    c = e._clone()
    assert c._settings() == e._settings() and c.optional and not c.has_data and c.calls == 0


def test_state_survives_subclass_post_init_override():
    class NoSuper(Echo):
        def __post_init__(self) -> None:
            pass  # does not call super()

    s = NoSuper("p.txt")
    assert not s.has_data and s.parent is None  # state came from __new__


def test_user_stream_needs_no_init_or_decorator(tmp_path):
    class Upper(Reader[str]):
        suffix: str = "!"

        def _read(self) -> str:
            return self.resolved_path.read_text().upper() + self.suffix

    (tmp_path / "a.txt").write_text("hi")
    assert Upper(tmp_path / "a.txt", suffix="?").data == "HI?"


def test_mutable_default_needs_factory():
    with pytest.raises(ValueError):

        class Bad(Reader[str]):
            opts: dict = {}  # dataclasses rejects this


def test_copy_and_pickle_roundtrip():
    e = Echo("p.txt", value="v").load()
    for c in (copy.copy(e), pickle.loads(pickle.dumps(e))):
        assert c._settings() == e._settings()


# --- caching ---


def test_reads_once_across_repeated_access():
    e = Echo("p.txt")
    e.data
    e.data
    e.load_all()
    e.data
    assert e.calls == 1


def test_changing_a_setting_clears_the_cache():
    e = Echo("p.txt", value="a")
    assert e.data == "a"
    e.value = "b"
    assert not e.has_data and e.data == "b" and e.calls == 2


def test_changing_name_or_description_keeps_the_cache():
    e = Echo("p.txt").load()
    e.description = "new"
    e.name = "renamed"
    assert e.has_data and e.calls == 1


def test_changing_path_resets_candidate(tmp_path):
    (tmp_path / "old.txt").write_text("o")
    (tmp_path / "other.txt").write_text("x")
    e = Echo(Paths(tmp_path / "new.txt", tmp_path / "old.txt"))
    assert e.resolved_path.name == "old.txt"
    e.path = tmp_path / "other.txt"
    assert e.resolved_path.name == "other.txt"
