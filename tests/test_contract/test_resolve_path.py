"""Tests for case-insensitive path resolution (``resolve_path``) and its use by streams."""

from pathlib import PurePosixPath

import pytest

from contraqctor.contract.base import AmbiguousPathError, Paths, Reader, optional, resolve_path
from contraqctor.contract.collection import Collection


class FakeFs:
    """A case-sensitive in-memory file system that counts folder listings."""

    def __init__(self, files: dict[str, str]):
        self.files = files
        self.listed: list[str] = []

    def entries(self, folder: str) -> list[str]:
        prefix = folder.rstrip("/") + "/"
        return sorted({f[len(prefix) :].split("/")[0] for f in self.files if f.startswith(prefix)})


class FakePath:
    """The parts of ``StreamPath`` that resolution and ``TextFile`` use, over a ``FakeFs``."""

    def __init__(self, fs: FakeFs, path: str):
        self.fs, self.p = fs, PurePosixPath(path)

    def __truediv__(self, key):
        return FakePath(self.fs, str(self.p / str(key)))

    def __str__(self):
        return str(self.p)

    def __fspath__(self):
        return str(self.p)

    def __eq__(self, other):
        return isinstance(other, FakePath) and other.p == self.p

    def __hash__(self):
        return hash(self.p)

    def open(self, *args, **kwargs):  # part of the path API checked by ``_as_path``
        raise NotImplementedError

    @property
    def name(self):
        return self.p.name

    def exists(self):
        key = str(self.p)
        return key in self.fs.files or bool(self.fs.entries(key))

    def iterdir(self):
        self.fs.listed.append(str(self.p))
        return [self / name for name in self.fs.entries(str(self.p))]

    def read_text(self, *args, **kwargs):
        return self.fs.files[str(self.p)]


class TextFile(Reader[str]):
    def _read(self) -> str:
        return self.resolved_path.read_text()


@pytest.fixture
def fs():
    return FakeFs(
        {
            "/s/behavior/Logs/endsession.json": "end",
            "/s/behavior/Logs/session_input.json": "input",
            "/s/behavior/Twins/a.json": "lower",
            "/s/behavior/Twins/A.json": "upper",
        }
    )


def test_exact_match_does_not_list(fs):
    base = FakePath(fs, "/s/behavior")
    assert resolve_path(base, PurePosixPath("Logs/endsession.json")) == base / "Logs/endsession.json"
    assert fs.listed == []


def test_single_case_insensitive_match_per_component(fs):
    base = FakePath(fs, "/s")
    resolved = resolve_path(base, PurePosixPath("Behavior/logs/EndSession.json"))
    assert str(resolved) == "/s/behavior/Logs/endsession.json"
    assert fs.listed == ["/s", "/s/behavior", "/s/behavior/Logs"]


def test_several_matches_raise_naming_them(fs):
    with pytest.raises(AmbiguousPathError, match=r"\['A.json', 'a.json'\]"):
        resolve_path(FakePath(fs, "/s/behavior"), PurePosixPath("Twins/A.JSON"))


def test_no_match_returns_exact_path(fs):
    base = FakePath(fs, "/s/behavior")
    assert resolve_path(base, PurePosixPath("Logs/missing.json")) == base / "Logs/missing.json"
    assert resolve_path(base, PurePosixPath("Nope/missing.json")) == base / "Nope/missing.json"


def test_shared_listings_list_each_folder_once(fs):
    base = FakePath(fs, "/s/behavior")
    listings: dict[str, list[str]] = {}
    for name in ("Session_Output.json", "SESSION_INPUT.json", "rig.json"):
        resolve_path(base, PurePosixPath("logs") / name, listings=listings)
    assert sorted(fs.listed) == ["/s/behavior", "/s/behavior/Logs"]


def test_custom_folder_lister():
    calls = []

    def lister(folder):
        calls.append(str(folder))
        return ["Data.CSV"]

    fs = FakeFs({})
    resolved = resolve_path(FakePath(fs, "/x"), PurePosixPath("data.csv"), list_folder=lister)
    assert str(resolved) == "/x/Data.CSV" and calls == ["/x"]


class Behavior(Collection):
    end_session = TextFile("Logs/EndSession.json")
    session = TextFile(Paths("Logs/Session_Output.json", "Logs/Session_Input.json"))
    twin = TextFile("Twins/a.JSON")
    maybe_twin = optional(TextFile("Twins/a.JSON"))
    missing = optional(TextFile("Logs/Missing.json"))


def test_streams_resolve_case_insensitively(fs):
    ds = Behavior(FakePath(fs, "/s/behavior")).load_all()
    assert ds.end_session.data == "end"
    assert str(ds.end_session.resolved_path) == "/s/behavior/Logs/endsession.json"
    assert ds.session.data == "input"  # the fallback, found case-insensitively
    assert ds.missing.is_absent


def test_ambiguity_is_a_load_error_even_when_optional(fs):
    ds = Behavior(FakePath(fs, "/s/behavior")).load_all()
    for stream in (ds.twin, ds.maybe_twin):
        assert stream.has_error and isinstance(stream._data.exception, AmbiguousPathError)
    described = {c["name"]: c["state"] for c in ds.describe()["children"]}
    assert described["twin"]["error"]["type"] == "AmbiguousPathError"


def test_real_folder_resolution(tmp_path):
    """Runs on any OS: on a case-insensitive file system the exact path already exists."""
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "endsession.json").write_text("end")
    (tmp_path / "logs" / "session_input.json").write_text("input")
    ds = Behavior(tmp_path)
    assert ds.end_session.data == "end"
    assert ds.session.data == "input"
    assert ds.end_session.resolved_path.exists()


def test_case_insensitive_match_warns_once(fs, caplog):
    base = FakePath(fs, "/s/behavior")
    with caplog.at_level("WARNING", logger="contraqctor.contract"):
        resolve_path(base, PurePosixPath("Logs/SESSION_INPUT.json"))
        resolve_path(base, PurePosixPath("Logs/SESSION_INPUT.json"))
    messages = [r.getMessage() for r in caplog.records]
    assert messages == [
        "Path '/s/behavior/Logs/SESSION_INPUT.json' does not exist; "
        "using case-insensitive match '/s/behavior/Logs/session_input.json'."
    ]


def test_exact_and_missing_paths_do_not_warn(fs, caplog):
    base = FakePath(fs, "/s/behavior")
    with caplog.at_level("WARNING", logger="contraqctor.contract"):
        resolve_path(base, PurePosixPath("Logs/endsession.json"))
        resolve_path(base, PurePosixPath("Logs/nothing.json"))
    assert caplog.records == []
