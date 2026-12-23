import io
import re
from pathlib import Path

import rich.tree
from rich.console import Console

from contraqctor.contract.base import Paths
from contraqctor.contract.collection import Collection
from contraqctor.contract.mux import MapFromPaths
from contraqctor.contract.render import print_contract, to_html, to_rich
from contraqctor.contract.utils import describe_contract

from .test_base import Echo
from .test_collection import Root
from .test_mux import PathEcho, folder  # noqa: F401  # fixture


def _render(renderable, width=200) -> str:
    console = Console(record=True, width=width, file=io.StringIO())
    console.print(renderable)
    return console.export_text()


def test_rich_tree_shows_names_and_markers(tmp_path):
    ds = Root(tmp_path).load_all()
    console = Console(record=True, width=200, file=io.StringIO())
    print_contract(ds, console=console)
    out = console.export_text()
    assert "Root" in out and "inner" in out and "maybe" in out and "○" in out and "●" in out


def test_ascii_fallback_on_narrow_encoding(tmp_path):
    stream = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    console = Console(file=stream, width=200)
    print_contract(Root(tmp_path).load_all(), console=console)  # must not raise UnicodeEncodeError
    stream.flush()
    out = stream.buffer.getvalue().decode("cp1252")
    assert "maybe" in out and "●" not in out


def test_html_is_escaped_fragment(tmp_path):
    class C(Collection):
        """<script>alert(1)</script>"""

        a = Echo("a.txt", description="<b>x</b>")

    html_out = to_html(C(tmp_path).describe())
    assert html_out.startswith('<div class="cqc-tree">') and "<script>" not in html_out
    assert "&lt;b&gt;x&lt;/b&gt;" in html_out and '<details class="cqc-d' in html_out
    # The description is also the line's tooltip, escaped like everything else.
    assert '<summary class="cqc-s" title="&lt;b&gt;x&lt;/b&gt;">' in html_out
    assert C(tmp_path)._repr_html_() == html_out


def test_html_css_is_scoped(tmp_path):
    css = re.search(r"<style>(.*?)</style>", to_html(Root(tmp_path).describe()), re.S).group(1)
    selectors = [s.strip() for block in css.split("}") if "{" in block for s in block.split("{")[0].split(",")]
    assert selectors and all(s.startswith(".cqc-tree") for s in selectors)


def test_rich_protocol(tmp_path):
    assert isinstance(Root(tmp_path).__rich__(), rich.tree.Tree)


def test_print_contract_accepts_class(capsys):
    print_contract(Root)
    assert "Root" in capsys.readouterr().out


# --- additional coverage ---


def test_terminal_lines(tmp_path):
    (tmp_path / "old.txt").write_text("o")

    class C(Collection):
        f = Echo(Paths("new.txt", "old.txt"))
        bad = Echo("bad.txt", fail=True)
        later = Echo("later.txt")

    c = C(tmp_path)
    c.f.load()
    c.bad.load()
    out = _render(to_rich(c.describe()))
    assert "C  Collection" in out
    assert "● f  Echo  old.txt (fallback)" in out
    assert "✖ bad  Echo  bad.txt  RuntimeError" in out
    assert "· later  Echo  later.txt  not loaded" in out


def _cp1252_console():
    stream = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    return Console(file=stream, width=200), stream


def test_rich_print_of_stream_falls_back_to_ascii(tmp_path):
    console, stream = _cp1252_console()
    console.print(Root(tmp_path).load_all())  # __rich__: must not raise UnicodeEncodeError
    stream.flush()
    out = stream.buffer.getvalue().decode("cp1252")
    assert "maybe_top" in out and "o maybe_top" in out and not set("●○✖·") & set(out)


def test_to_rich_tree_falls_back_to_ascii_when_printed(tmp_path):
    console, stream = _cp1252_console()
    console.print(to_rich(Root(tmp_path).load_all().describe()))
    stream.flush()
    assert "●" not in stream.buffer.getvalue().decode("cp1252")


def test_fallback_in_subfolder_is_marked(tmp_path):
    (tmp_path / "new").mkdir()
    (tmp_path / "new" / "x.csv").write_text("o")

    class C(Collection):
        f = Echo(Paths("x.csv", "new/x.csv"))

    d = C(tmp_path).describe()
    assert d["children"][0]["state"]["fallback_used"] is True
    assert "f  Echo  new/x.csv (fallback)" in _render(to_rich(d))


def test_primary_in_use_is_not_marked(tmp_path):
    (tmp_path / "x.csv").write_text("o")

    class C(Collection):
        f = Echo(Paths("x.csv", "new/x.csv"))

    d = C(tmp_path).describe()
    assert d["children"][0]["state"]["fallback_used"] is False and "(fallback)" not in _render(to_rich(d))


def test_unreachable_store_does_not_break_rendering(tmp_path, monkeypatch):
    class C(Collection):
        f = Echo(Paths("a.txt", "b.txt"))

    def boom(self):
        raise PermissionError("store unreachable")

    monkeypatch.setattr(Path, "exists", boom)
    c = C(tmp_path)
    state = c.describe()["children"][0]["state"]
    assert state["resolved_path"] is None and state["error"] == {
        "type": "PermissionError",
        "message": "store unreachable",
    }
    assert "store unreachable" in c._repr_html_() and isinstance(c.__rich__(), rich.tree.Tree)


def test_terminal_root_dataset_aliases_and_optional(tmp_path):
    out = _render(to_rich(Root(tmp_path).load_all().describe()))
    assert "Root  Dataset v1.2.3" in out
    assert "inner  Collection  inner/" in out
    assert "○ maybe_top  Echo  maybe_top.txt  optional · absent" in out
    assert "alias: old_top (deprecated), also_top" in out


def test_terminal_ascii_markers(tmp_path):
    out = _render(to_rich(Root(tmp_path).load_all().describe(), ascii_only=True))
    assert "o maybe_top" in out and "+ top" in out and "optional, absent" in out
    assert not set("●○✖·") & set(out)


def test_terminal_class_description_has_no_markers():
    out = _render(to_rich(describe_contract(Root)))
    assert "top  Echo  top.txt" in out and not set("●○✖·") & set(out)


def test_terminal_dynamic(folder):  # noqa: F811
    m = MapFromPaths(folder / "things", factory=PathEcho, include=["*.txt"])
    assert "· things  MapFromPaths[PathEcho]" in _render(to_rich(m.describe()))
    m.load()
    out = _render(to_rich(m.describe()))
    assert "● things  MapFromPaths[PathEcho]" in out and "2 children" in out and "· a  PathEcho  a.txt" in out


def test_terminal_does_not_interpret_markup(tmp_path):
    class C(Collection):
        a = Echo("[bold]x[/bold].txt", name="n[red]")

    out = _render(to_rich(C(tmp_path).describe()))
    assert "[bold]x[/bold].txt" in out and "n[red]" in out


def test_html_structure(tmp_path):
    ds = Root(tmp_path).load_all()
    html_out = to_html(ds.describe())
    assert html_out.count("<style>") == 1 and html_out.endswith("</div>")
    assert html_out.count("<details") == html_out.count("</details>")
    # The dataset and the inner collection start open; every stream starts closed.
    assert html_out.count('<details class="cqc-d cqc-group" open>') == 2
    assert '<details class="cqc-d cqc-leaf">' in html_out
    assert "http" not in html_out and "<script" not in html_out and "<link" not in html_out
    # Opening a stream shows how to reach it and where it lives, from the dataset root.
    assert ">ds.inner.a<" in html_out and "<code>inner/a.txt</code>" in html_out and ">ds.top<" in html_out
    assert "Contract version 1.2.3" in html_out
    # State: the optional stream that is missing is tagged and counted; aliases are listed.
    assert 'cqc-absent">absent</span>' in html_out and "1 absent" in html_out
    assert "deprecated name: old_top" in html_out and "also: also_top" in html_out


def test_html_of_a_contract_class_shows_no_state():
    # What a docs build renders: the contract class, with no dataset on disk.
    html_out = to_html(describe_contract(Root))
    assert ">absent<" not in html_out and ">error<" not in html_out and ">not loaded<" not in html_out
    assert ">ds.inner.a<" in html_out


def test_html_dynamic_children_are_closed_lines(folder):  # noqa: F811  # fixture
    m = MapFromPaths(folder / "things", factory=PathEcho, include=["*.txt"]).load()
    html_out = to_html(m.describe())
    # A loaded dynamic collection starts closed; its children are lines that open onto their facts.
    assert '<details class="cqc-d cqc-group">' in html_out and " open>" not in html_out
    assert '<code class="cqc-file">a.txt</code>' in html_out and "<dt>Path</dt><dd><code>a.txt</code>" in html_out
