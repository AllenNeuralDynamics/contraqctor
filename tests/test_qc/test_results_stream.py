"""Tests for recording the contract path of the stream a QC suite checks."""

import pytest
from conftest import SimpleDataStream

from contraqctor.contract.collection import Collection, Dataset, deprecated_alias
from contraqctor.contract.mux import MapFromPaths
from contraqctor.qc.base import Suite
from contraqctor.qc.results import StreamRef, primary_stream, stream_ref


class Inner(Collection):
    a = SimpleDataStream("a.txt")


class Root(Dataset):
    inner = Inner("inner")
    top = SimpleDataStream("top.txt")
    old_top = deprecated_alias(top)
    things = MapFromPaths("things", factory=SimpleDataStream, include=["*.txt"])


class Holds(Suite):
    def __init__(self, *streams, stream=None, **named):
        for i, s in enumerate(streams):
            setattr(self, f"s{i}", s)
        for k, v in named.items():
            setattr(self, k, v)
        if stream is not None:
            self.stream = stream

    def test_nothing(self):
        pass


@pytest.fixture
def ds(tmp_path):
    (tmp_path / "things").mkdir()
    for n in ("x.txt", "y.txt"):
        (tmp_path / "things" / n).write_text(n)
    return Root(tmp_path)


def test_declared_stream_path(ds):
    assert stream_ref(Holds(ds.inner.a)) == StreamRef(path=["inner", "a"], instance=[])


def test_dynamic_child_instance(ds):
    assert stream_ref(Holds(ds.things["x"])) == StreamRef(path=["things"], instance=["x"])


def test_explicit_stream_attribute_wins(ds):
    suite = Holds(ds.inner.a, stream=ds.top)
    assert primary_stream(suite) is ds.top
    assert stream_ref(suite) == StreamRef(path=["top"], instance=[])


def test_first_stream_in_insertion_order(ds):
    assert primary_stream(Holds(ds.top, ds.inner.a)) is ds.top


def test_alias_records_canonical_name(ds):
    with pytest.warns(DeprecationWarning):
        stream = ds.old_top
    assert stream_ref(Holds(stream)) == StreamRef(path=["top"], instance=[])


def test_no_stream():
    suite = Holds(value=3)
    assert primary_stream(suite) is None
    assert stream_ref(suite) is None


def test_unparented_stream_uses_its_name():
    assert stream_ref(Holds(SimpleDataStream("z.txt", name="lonely"))) == StreamRef(path=["lonely"], instance=[])


def test_root_dynamic_collection_cuts_at_root(tmp_path):
    (tmp_path / "x.txt").write_text("x")
    m = MapFromPaths(tmp_path, factory=SimpleDataStream, include=["*.txt"], name="many")
    assert stream_ref(Holds(m["x"])) == StreamRef(path=["many"], instance=["x"])


def test_dynamic_child_keeps_raw_name(ds, tmp_path):
    (tmp_path / "things" / "FooBar.txt").write_text("f")
    ds = Root(tmp_path)
    assert stream_ref(Holds(ds.things["FooBar"])) == StreamRef(path=["things"], instance=["FooBar"])
