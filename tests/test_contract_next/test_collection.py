from pathlib import Path

import pytest

from contraqctor._contract_next.base import optional
from contraqctor._contract_next.collection import Collection, Dataset, alias, deprecated_alias

from .test_base import Echo


class Inner(Collection):
    """Inner docs."""

    a = Echo("a.txt", value="A")
    maybe = optional(Echo("maybe.txt"))


class Root(Dataset):
    version = "1.2.3"
    inner = Inner("inner")
    top = Echo("top.txt")
    maybe_top = optional(Echo("maybe_top.txt"))
    old_top = deprecated_alias(top)
    also_top = alias(top)


def test_children_are_bound_and_named(tmp_path):
    ds = Root(tmp_path)
    assert ds.inner.a.name == "a" and ds.inner.a.resolved_name == "Root::inner::a"
    assert ds.inner.a.resolved_path == tmp_path / "inner" / "a.txt"
    assert ds.inner.a.parent is ds.inner and ds.inner.parent is ds


def test_class_access_returns_template(tmp_path):
    ds = Root(tmp_path)
    assert Root.top is not ds.top and Root.top.parent is None


def test_instances_are_independent(tmp_path):  # Review Focus 1
    a, b = Root(tmp_path / "a"), Root(tmp_path / "b")
    assert a.inner is not b.inner and a.inner.a is not b.inner.a
    a.inner.a.value = "changed"
    a.inner.a.load()
    assert b.inner.a.value == "A" and Inner.a.value == "A" and not b.inner.a.has_data
    assert not Inner.a.has_data


def test_optional_child_is_tagged_stream_not_none(tmp_path):
    ds = Root(tmp_path)
    assert isinstance(ds.inner.maybe, Echo) and ds.inner.maybe.optional and not ds.inner.a.optional
    assert ds.inner.maybe.resolved_path == tmp_path / "inner" / "maybe.txt"


def test_absent_optional_children_are_iterated_but_not_errors(tmp_path):
    ds = Root(tmp_path).load_all()
    assert [s.name for s in ds.inner] == ["a", "maybe"]
    assert ds.inner.maybe.is_absent and ds.maybe_top.is_absent and not ds.top.is_absent
    assert ds.collect_errors() == []
    assert ds.load_all(strict=True) is ds


def test_no_filesystem_access_at_construction(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "exists", lambda self: (_ for _ in ()).throw(AssertionError("touched disk")))
    Root(tmp_path)


def test_getitem_by_name(tmp_path):
    ds = Root(tmp_path)
    assert ds["inner"]["a"] is ds.inner.a and ds["maybe_top"] is ds.maybe_top
    with pytest.raises(KeyError):
        ds["nope"]


def test_iteration_order_and_walk(tmp_path):
    ds = Root(tmp_path)
    assert [s.name for s in ds] == ["inner", "top", "maybe_top"]
    assert [s.name for s in ds.walk()] == ["inner", "a", "maybe", "top", "maybe_top"]


def test_collection_is_always_loaded(tmp_path):
    ds = Root(tmp_path)
    assert ds.has_data and ds.is_collection and ds.data == [ds.inner, ds.top, ds.maybe_top] and ds.load() is ds


def test_root_name_is_class_name_attribute_name_is_snake(tmp_path):
    class VrForaging(Dataset):
        top = Echo("t")

    class Outer(Collection):
        vr_foraging = VrForaging("x")

    assert VrForaging(tmp_path).name == "VrForaging" and Outer(tmp_path).vr_foraging.name == "vr_foraging"
    assert VrForaging(tmp_path, name="custom").name == "custom"


def test_shared_template_gets_each_attribute_name(tmp_path):
    shared = Echo("s.txt")

    class C(Collection):
        first = shared
        second = shared

    c = C(tmp_path)
    assert (c.first.name, c.second.name) == ("first", "second") and c.first is not c.second
    assert shared.name == "s" and shared.parent is None


# --- aliases (Review Focus 7) ---


def test_alias_is_same_bound_object(tmp_path):
    ds = Root(tmp_path)
    assert ds.also_top is ds.top and Root.also_top is Root.top
    assert Root(tmp_path / "b").also_top is not ds.top


def test_deprecated_alias_warns_and_is_same_object(tmp_path):
    ds = Root(tmp_path)
    with pytest.warns(DeprecationWarning, match="old_top"):
        assert ds.old_top is ds.top
    with pytest.warns(DeprecationWarning):
        assert ds["old_top"] is ds.top


def test_alias_does_not_warn(tmp_path, recwarn):
    Root(tmp_path).also_top
    assert not [w for w in recwarn if issubclass(w.category, DeprecationWarning)]


def test_aliases_are_not_children(tmp_path):
    ds = Root(tmp_path)
    assert "old_top" not in [s.name for s in ds.walk()] and "also_top" not in [s.name for s in ds]


def test_alias_name_collision_raises():
    with pytest.raises(TypeError, match="dup"):

        class Bad(Collection):
            dup_target = Echo("a", name="dup")
            other = Echo("b")
            dup = alias(other)


def test_alias_target_must_be_declared_child():
    with pytest.raises(TypeError):

        class Bad(Collection):
            a = alias(Echo("stray"))


def test_description_defaults_to_docstring(tmp_path):
    assert Root(tmp_path).inner.description == "Inner docs."
    assert Inner("x", description="explicit").description == "explicit"


def test_explicit_name_overrides_attribute():
    class C(Collection):
        thing = Echo("t.txt", name="Other")

    c = C(".")
    assert c.thing.name == "Other" and c["Other"] is c.thing


def test_inheritance_adds_and_overrides_in_place(tmp_path):
    class Base(Collection):
        one = Echo("1")
        two = Echo("2")

    class Child(Base):
        three = Echo("3")
        one = Echo("1b", value="new")

    c = Child(tmp_path)
    assert [s.name for s in c] == ["one", "two", "three"] and c.one.value == "new"
    assert Base(tmp_path).one.value == "x"


def test_reserved_attribute_name_raises():
    with pytest.raises(TypeError, match="data"):

        class Bad(Collection):
            data = Echo("d.txt")


def test_duplicate_stream_names_raise():
    with pytest.raises(TypeError, match="dup"):

        class Bad(Collection):
            a = Echo("a", name="dup")
            b = Echo("b", name="dup")


def test_dataset_version():
    assert Root.version == "1.2.3" and Dataset.version == "0.0.0"
    with pytest.raises(ValueError):

        class Bad(Dataset):
            version = "not-semver"


def test_annotations_are_ignored(tmp_path):
    class C(Collection):
        typed: Echo = Echo("t.txt")
        weird: "DoesNotExist | None" = Echo("w.txt")  # noqa: F821  # never evaluated

    c = C(tmp_path)
    assert isinstance(c.typed, Echo) and isinstance(c.weird, Echo) and not c.weird.optional
