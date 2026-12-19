"""Render a contract description as a terminal tree (``rich``) or an HTML fragment (Jupyter).

Both renderers take the dictionary returned by ``describe()`` / ``describe_contract`` and draw
one line per stream: a status marker, the name, the type, the path and a few notes.
"""

import html
import json
from typing import Any

import rich.console
import rich.text
import rich.tree

from .base import DataStream
from .collection import Collection
from .utils import describe_contract

__all__ = ["print_contract", "to_html", "to_rich"]

_MARKERS = {"loaded": "●", "absent": "○", "error": "✖", "unloaded": "·"}
_ASCII_MARKERS = {"loaded": "+", "absent": "o", "error": "x", "unloaded": "."}

_RICH_STYLES = {
    "marker-loaded": "green",
    "marker-absent": "dim",
    "marker-error": "bold red",
    "marker-unloaded": "dim",
    "name": "bold",
    "type": "cyan",
    "path": "blue",
    "fallback": "yellow",
    "note": "dim",
    "note-error": "red",
}

_CSS = (
    # Follows the host page's font and colors; one blue for Python expressions.
    ".cqc-tree{--cqc-muted:color-mix(in srgb,currentColor 60%,transparent);"
    "--cqc-rule:color-mix(in srgb,currentColor 14%,transparent);--cqc-code:#2f6db3;"
    "--cqc-err:#c4402f;--cqc-warn:#a8770e;line-height:1.5}"
    ".cqc-tree code{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:.88em;"
    "background:none;padding:0;border-radius:0;color:inherit;word-break:normal}"
    ".cqc-tree .cqc-table code,.cqc-tree .cqc-shead code{font-size:.95em}"
    ".cqc-tree p{margin:0}"
    # Dataset heading.
    ".cqc-tree .cqc-head{margin:0 0 .5em}"
    ".cqc-tree .cqc-title{font-size:1.4em;font-weight:650;line-height:1.25}"
    ".cqc-tree .cqc-sub,.cqc-tree .cqc-muted{color:var(--cqc-muted)}"
    ".cqc-tree .cqc-head p{margin-top:.4em;max-width:75ch}"
    # One section per collection: heading line, description, table of its streams.
    ".cqc-tree .cqc-section{margin:2.2em 0 0}"
    ".cqc-tree .cqc-shead{display:flex;flex-wrap:wrap;align-items:baseline;gap:.15em 1em;"
    "padding-bottom:.35em;border-bottom:2px solid var(--cqc-rule)}"
    ".cqc-tree .cqc-sname{font-weight:650;font-size:1.12em}"
    ".cqc-tree .cqc-folder{margin-left:auto}"
    ".cqc-tree .cqc-section>p{margin:.6em 0 0;max-width:75ch}"
    ".cqc-tree .cqc-scroll{overflow-x:auto;margin-top:.5em}"
    ".cqc-tree .cqc-table{border-collapse:collapse;width:100%;min-width:44em;table-layout:fixed;font-size:.92em;display:table;margin:0;"
    "border:0;box-shadow:none;border-radius:0}"
    ".cqc-tree .cqc-table th,.cqc-tree .cqc-table td{text-align:left;vertical-align:top;"
    "padding:.5em 1.4em .5em 0;border:0;border-bottom:1px solid var(--cqc-rule);background:none;min-width:0}"
    ".cqc-tree .cqc-table th{font-weight:600;color:var(--cqc-muted);font-size:.92em}"
    ".cqc-tree .cqc-table td:last-child,.cqc-tree .cqc-table th:last-child{padding-right:0}"
    # The same column widths in every section, so the tables line up down the page.
    ".cqc-tree .cqc-c-attr{width:22%}.cqc-tree .cqc-c-file{width:22%}.cqc-tree .cqc-c-reader{width:16%}"
    ".cqc-tree .cqc-table td code{overflow-wrap:anywhere}"
    ".cqc-tree .cqc-access{color:var(--cqc-code)}"
    ".cqc-tree .cqc-line{display:block;color:var(--cqc-muted);font-size:.9em}"
    # Tags and problems.
    ".cqc-tree .cqc-tag{display:inline-block;font-size:.8em;color:var(--cqc-muted);"
    "border:1px solid var(--cqc-rule);border-radius:3px;padding:0 .4em;margin:.15em .3em 0 0;white-space:nowrap}"
    ".cqc-tree .cqc-error{color:var(--cqc-err);border-color:currentColor}"
    ".cqc-tree .cqc-absent{color:var(--cqc-warn);border-color:currentColor}"
    ".cqc-tree .cqc-message{display:block;color:var(--cqc-err);font-size:.9em;overflow-wrap:anywhere}"
)

_Segment = tuple[str, str]
"""``(role, text)``; the role picks the rich style or the CSS class; an empty role is plain text."""


def _short_name(qualified: str) -> str:
    """Return the last component of a dotted name.

    Args:
        qualified: A ``module.QualName`` string.

    Returns:
        The last component.
    """
    return qualified.rsplit(".", 1)[-1]


def _type_label(description: dict[str, Any]) -> str:
    """Return the type shown for a node.

    Collections show ``Collection`` (or ``Dataset v<version>``); other streams show their class
    name, followed by ``[Model]`` / ``[Factory]`` when a ``model`` or ``factory`` setting names a class.

    Args:
        description: The node's description.

    Returns:
        The label.
    """
    if description["kind"] == "collection":
        return f"Dataset v{description['version']}" if "version" in description else "Collection"
    label = _short_name(description["type"])
    settings = description["settings"] or {}
    parameter = settings.get("model") or settings.get("factory")
    if isinstance(parameter, str):
        label += f"[{_short_name(parameter)}]"
    return label


def _path_segments(description: dict[str, Any]) -> list[_Segment]:
    """Return the path shown for a node: the candidate in use, marked when it is a fallback.

    Args:
        description: The node's description.

    Returns:
        The path segments; empty when the node reports no path.
    """
    path = description["path"]
    if path is None:
        return []
    candidates = description["path_candidates"] or [path]
    state = description["state"]
    shown, fallback = path, False
    if state is not None and state.get("fallback_used"):
        # Which fallback: the longest one the resolved path ends with (the primary is excluded,
        # since ``describe`` already decided a fallback is in use).
        resolved = state["resolved_path"] or ""
        matches = [c for c in candidates[1:] if resolved == c or resolved.endswith("/" + c)]
        shown = max(matches, key=len) if matches else path
        fallback = True
    if description["kind"] != "stream" and not shown.endswith("/"):
        shown += "/"
    segments: list[_Segment] = [("path", shown)]
    if fallback:
        segments += [("", " "), ("fallback", "(fallback)")]
    return segments


def _detail_note(key: str, value: Any) -> str:
    """Format one ``details`` entry.

    Args:
        key: Detail name.
        value: Detail value.

    Returns:
        ``"41 registers"`` for ``n_registers=41``, ``"3 columns"`` for a list, else ``"key=value"``.
    """
    if key.startswith("n_") and isinstance(value, int) and not isinstance(value, bool):
        return f"{value} {key[2:].replace('_', ' ')}"
    if isinstance(value, list):
        return f"{len(value)} {key}"
    return f"{key}={value}"


def _notes(description: dict[str, Any]) -> list[_Segment]:
    """Return the notes shown after the path: details, optional tag, status, aliases, child count.

    Args:
        description: The node's description.

    Returns:
        One segment per note.
    """
    notes: list[_Segment] = [("note", _detail_note(k, v)) for k, v in (description["details"] or {}).items()]
    if description.get("best_effort"):
        notes.append(("fallback", f"best effort: {description['best_effort']}"))
    if description.get("optional_children"):
        notes.append(("note", "optional with children"))
    elif description["optional"]:
        notes.append(("note", "optional"))
    state = description["state"]
    if state is not None:
        status = state["status"]
        if status == "absent":
            notes.append(("note", "absent"))
        elif status == "error":
            notes.append(("note-error", (state["error"] or {}).get("type", "error")))
        elif status == "unloaded":
            notes.append(("note", "not loaded"))
    aliases = description["aliases"]
    if aliases:
        names = ", ".join(a["name"] + (" (deprecated)" if a["deprecated"] else "") for a in aliases)
        notes.append(("note", f"alias: {names}"))
    children = description["children"]
    if description["kind"] == "dynamic" and children is not None:
        notes.append(("note", f"{len(children)} {'child' if len(children) == 1 else 'children'}"))
    return notes


def _line(description: dict[str, Any], *, ascii_only: bool, type_label: str | None = None) -> list[_Segment]:
    """Build the one-line summary of a node.

    Args:
        description: The node's description.
        ascii_only: Use ASCII markers and separators.
        type_label: The type shown, instead of the one derived from the description.

    Returns:
        The segments of the line.
    """
    segments: list[_Segment] = []
    state = description["state"]
    if state is not None and description["kind"] != "collection":
        status = state["status"]
        markers = _ASCII_MARKERS if ascii_only else _MARKERS
        segments += [(f"marker-{status}", markers[status]), ("", " ")]
    segments.append(("name", description["name"]))
    segments += [("", "  "), ("type", type_label or _type_label(description))]
    path = _path_segments(description)
    if path:
        segments += [("", "  "), *path]
    notes = _notes(description)
    if notes:
        separator = ", " if ascii_only else " · "
        segments.append(("", "  "))
        for index, note in enumerate(notes):
            if index:
                segments.append(("", separator))
            segments.append(note)
    return segments


class _ContractTree(rich.tree.Tree):
    """A tree that re-renders itself with ASCII markers on a console that cannot encode the symbols."""

    def __init__(
        self,
        label: rich.text.Text,
        *,
        description: dict[str, Any],
        ascii_only: bool,
        metadata: rich.tree.Tree | None = None,
    ) -> None:
        super().__init__(label, guide_style="dim")
        self._description = description
        self._ascii_only = ascii_only
        self.metadata = metadata

    def __rich_console__(
        self, console: rich.console.Console, options: rich.console.ConsoleOptions
    ) -> rich.console.RenderResult:
        """Render the tree, switching to ASCII markers when ``options.encoding`` needs it.

        Args:
            console: The console rendering the tree.
            options: The render options, including the target encoding.

        Yields:
            The rendered segments.
        """
        if not self._ascii_only and _needs_ascii(options.encoding):
            yield from to_rich(self._description, ascii_only=True).__rich_console__(console, options)
            return
        if self.metadata is not None:
            yield from console.render(self.metadata, options)
        yield from super().__rich_console__(console, options)


def to_rich(description: dict[str, Any], *, ascii_only: bool = False) -> rich.tree.Tree:
    """Build a ``rich`` tree from a description.

    Markers: loaded ``●``, absent ``○``, error ``✖``, not loaded ``·`` (ASCII: ``+ o x .``).
    The dataset's ``metadata`` (when the description has one) is drawn as a separate tree,
    printed before the stream tree and kept in the returned tree's ``metadata`` attribute.
    Collections have no marker, nor does any node of a description made without state. The
    tree switches to ASCII markers by itself when printed to a console whose encoding cannot
    represent the symbols, so printing it never raises ``UnicodeEncodeError``.

    Args:
        description: The output of ``describe()`` / ``describe_contract``.
        ascii_only: Always use ASCII markers and separators.

    Returns:
        The tree; print it with a ``rich`` console.
    """

    def label(node: dict[str, Any], type_label: str | None = None) -> rich.text.Text:
        """Build the styled line of one node."""
        text = rich.text.Text()
        for role, part in _line(node, ascii_only=ascii_only, type_label=type_label):
            text.append(part, style=_RICH_STYLES.get(role, ""))
        return text

    def add_children(tree: rich.tree.Tree, node: dict[str, Any]) -> None:
        """Add the children of ``node`` under ``tree``, recursively."""
        for child in node["children"] or []:
            add_children(tree.add(label(child)), child)

    metadata_tree = None
    metadata = description.get("metadata")
    if metadata is not None:
        metadata_tree = rich.tree.Tree(label(metadata, _short_name(metadata["type"])), guide_style="dim")
        add_children(metadata_tree, metadata)
    tree = _ContractTree(label(description), description=description, ascii_only=ascii_only, metadata=metadata_tree)
    add_children(tree, description)
    return tree


_GLYPHS = "".join(_MARKERS.values()) + "·"
"""Every non-ASCII character the renderers emit (markers and the notes separator)."""


def _needs_ascii(encoding: str) -> bool:
    """Whether the encoding cannot represent the tree glyphs.

    Shared by every rich entry point (``print_contract``, ``DataStream.__rich__``, ``to_rich``).

    Args:
        encoding: An encoding name.

    Returns:
        True if any of ``●○✖·`` cannot be encoded.
    """
    try:
        _GLYPHS.encode(encoding)
    except (UnicodeEncodeError, LookupError):
        return True
    return False


def print_contract(
    target: DataStream[Any] | type[Collection],
    *,
    check_presence: bool = True,
    console: rich.console.Console | None = None,
) -> None:
    """Print a contract as a tree.

    ASCII markers are used when the console's encoding cannot represent the symbols.

    Args:
        target: A stream (usually a dataset instance), or a ``Collection`` subclass.
        check_presence: Whether to show each stream's state; ignored for a class.
        console: The console to print to; a new default console when None.

    Examples:
        ```python
        print_contract(VrForaging("path/to/session").load_all())
        ```
    """
    console = console if console is not None else rich.console.Console()
    description = describe_contract(target, check_presence=check_presence)
    console.print(to_rich(description, ascii_only=_needs_ascii(console.encoding)))


def _value_text(value: Any) -> str:
    """Format a JSON-safe value for HTML (before escaping).

    Args:
        value: The value.

    Returns:
        Strings as they are, ``none`` for None, anything else as JSON.
    """
    if value is None:
        return "none"
    return value if isinstance(value, str) else json.dumps(value)


def _esc(text: Any) -> str:
    """Escape text for HTML.

    Args:
        text: Any value; converted with ``str``.

    Returns:
        The escaped text.
    """
    return html.escape(str(text))


def _folder(folder: str, path: str | None) -> str:
    """Join a collection's own path onto its parent's folder, as a folder.

    Args:
        folder: The parent's folder from the dataset root (``""`` at the root, else ending in ``/``).
        path: The collection's own declared path, or None when it has none.

    Returns:
        The collection's folder from the dataset root, ending in ``/`` unless it is the root.
    """
    joined = folder if path is None else folder + path
    return joined if not joined or joined.endswith("/") else joined + "/"


def _access(parent: str, description: dict[str, Any]) -> str:
    """Return the Python expression that reaches a node from its parent.

    Args:
        parent: The expression that reaches the parent (``ds`` at the root, ``""`` for a relative one).
        description: The node's description.

    Returns:
        ``ds.behavior.harp_behavior`` (or ``.harp_behavior`` when relative), or ``["Name"]`` for a
        child without an attribute.
    """
    attribute = description.get("attribute")
    if attribute:
        return f"{parent}.{attribute}"
    return f'{parent}["{description["name"]}"]'


def _is_section(description: dict[str, Any]) -> bool:
    """Whether a node gets its own section (it has children) rather than a table row.

    Args:
        description: The node's description.

    Returns:
        True for collections, and for dynamic collections once their children are loaded.
    """
    return description["children"] is not None and description["kind"] != "stream"


def _problems(description: dict[str, Any]) -> tuple[int, int]:
    """Count the errored and absent streams under a node (the node included).

    Args:
        description: The node's description.

    Returns:
        ``(errors, absent)``; both zero when the description has no state.
    """
    state = description["state"]
    errors = int(state is not None and state["status"] == "error")
    absent = int(state is not None and state["status"] == "absent")
    for child in description["children"] or []:
        child_errors, child_absent = _problems(child)
        errors += child_errors
        absent += child_absent
    return errors, absent


def _tags(description: dict[str, Any], inherited: bool = False) -> str:
    """Return the short tags of a node: state, optional, aliases.

    Args:
        description: The node's description.
        inherited: Whether an ancestor is optional with all its contents (then a plain
            ``optional`` is left out).

    Returns:
        The HTML of the tags (possibly empty).
    """
    tags: list[str] = []
    state = description["state"]
    if state is not None:
        status = state["status"]
        if status == "error":
            tags.append('<span class="cqc-tag cqc-error">error</span>')
        elif status == "absent":
            tags.append('<span class="cqc-tag cqc-absent">absent</span>')
        elif status == "unloaded":
            tags.append('<span class="cqc-tag">not loaded</span>')
        if state.get("fallback_used"):
            tags.append('<span class="cqc-tag cqc-absent">fallback path</span>')
    if description.get("optional_children"):
        tags.append('<span class="cqc-tag">optional, contents too</span>')
    elif description["optional"] and not inherited:
        tags.append('<span class="cqc-tag">optional</span>')
    for alias in description["aliases"] or []:
        word = "deprecated name" if alias["deprecated"] else "also"
        tags.append(f'<span class="cqc-tag">{word}: {_esc(alias["name"])}</span>')
    return "".join(tags)


def _file(description: dict[str, Any]) -> str:
    """Return a node's file or folder name, relative to its parent's folder.

    A Harp register has no declared path and is shown at the file it resolved to; a dynamic
    collection without a path is shown by its include patterns.

    Args:
        description: The node's description.

    Returns:
        The name, ending in ``/`` for a folder (empty when there is nothing to show).
    """
    settings = description["settings"] or {}
    path = description["path"]
    state = description["state"]
    if path is None and description["kind"] == "dynamic" and settings.get("include"):
        return ", ".join(settings["include"])
    if path is None and description["kind"] == "stream" and state and state["resolved_path"]:
        return state["resolved_path"].replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
    if path is None:
        return ""
    return path + "/" if description["kind"] != "stream" and not path.endswith("/") else path


def _reader(description: dict[str, Any]) -> str:
    """Return the reader cell of a row: what reads the file and what it loads as.

    Args:
        description: The node's description.

    Returns:
        The HTML, for example ``Csv`` with a muted ``loads as DataFrame`` line.
    """
    reader = _short_name(description["type"])
    settings = description["settings"] or {}
    if description["kind"] == "dynamic":
        factory = settings.get("factory")
        if reader == "HarpDevice":
            return "Harp device"
        if isinstance(factory, str):
            made = _short_name(factory)
            made = made if made[:1].isupper() else "stream"
            return f'{_esc(reader)}<span class="cqc-line">one {_esc(made)} per match</span>'
        return _esc(reader)
    data_type = description["data_type"]
    model = settings.get("model")
    loads = _short_name(data_type) if data_type else _short_name(model) if isinstance(model, str) else None
    if loads is None or loads == reader:
        return _esc(reader)
    return f'{_esc(reader)}<span class="cqc-line">loads as {_esc(loads)}</span>'


def _message(description: dict[str, Any]) -> str:
    """Return a node's load error, when its state carries one.

    Args:
        description: The node's description.

    Returns:
        The HTML (possibly empty).
    """
    state = description["state"]
    if state is None or not state["error"]:
        return ""
    error = state["error"]
    return f'<span class="cqc-message">{_esc(error["type"])}: {_esc(error["message"])}</span>'


def _table(rows: list[dict[str, Any]], inherited: bool) -> str:
    """Render the streams of one collection as a table.

    Args:
        rows: The descriptions of the streams (and of dynamic collections that are not loaded).
        inherited: Whether the collection is optional with all its contents.

    Returns:
        The HTML table, wrapped so it scrolls sideways on a narrow page.
    """
    # One column per detail (``address`` for Harp registers), in first-seen order.
    keys = list(dict.fromkeys(key for row in rows for key in (row["details"] or {})))
    body = []
    for row in rows:
        file = _file(row)
        fallbacks = (row["path_candidates"] or [])[1:]
        others = "".join(f'<span class="cqc-line">or <code>{_esc(c)}</code></span>' for c in fallbacks)
        settings = {k: v for k, v in (row["settings"] or {}).items() if k not in ("factory", "include", "exclude")}
        hint = "; ".join(f"{k}: {_value_text(v)}" for k, v in settings.items())
        tags = _tags(row, inherited)
        body.append(
            f'<tr><td><code class="cqc-access">{_esc(_access("", row))}</code>'
            + (f"<br>{tags}" if tags else "")
            + f"</td><td><code>{_esc(file)}</code>{others}</td>"
            + f'<td title="{_esc(hint)}">{_reader(row)}</td>'
            + "".join(f"<td>{_esc(_value_text((row['details'] or {}).get(key)))}</td>" for key in keys)
            + f'<td class="cqc-desc">{_esc(row["description"] or "")}{_message(row)}</td></tr>'
        )
    titles = "".join(f"<th>{_esc(key.replace('_', ' ').capitalize())}</th>" for key in keys)
    head = f"<tr><th>Attribute</th><th>File</th><th>Reader</th>{titles}<th>Description</th></tr>"
    cols = (
        '<colgroup><col class="cqc-c-attr"><col class="cqc-c-file"><col class="cqc-c-reader">'
        + "<col>" * len(keys)
        + "<col></colgroup>"
    )
    return (
        f'<div class="cqc-scroll"><table class="cqc-table">{cols}<thead>{head}</thead>'
        f"<tbody>{''.join(body)}</tbody></table></div>"
    )


def _section(
    description: dict[str, Any], title: str, access: str, folder: str, inherited: bool, *, extra: str = ""
) -> str:
    """Render one collection: a heading line, its description and a table of its streams.

    Args:
        description: The collection's description.
        title: The heading text.
        access: The expression that reaches the collection.
        folder: The collection's folder from the dataset root.
        inherited: Whether the collection is optional with all its contents (from an ancestor).
        extra: More HTML for the heading line (for example a counted note).

    Returns:
        The HTML of the section (its sub-collections are rendered separately).
    """
    children = description["children"] or []
    rows = [c for c in children if not _is_section(c)]
    errors, absent = _problems(description)
    counts = []
    if errors:
        counts.append(f'<span class="cqc-tag cqc-error">{errors} {"error" if errors == 1 else "errors"}</span>')
    if absent:
        counts.append(f'<span class="cqc-tag cqc-absent">{absent} absent</span>')
    where = f'<code class="cqc-folder cqc-muted">{_esc(folder or "./")}</code>'
    heading = (
        f'<div class="cqc-shead"><span class="cqc-sname">{_esc(title)}</span>'
        f'<code class="cqc-access">{_esc(access)}</code>{_tags(description, inherited)}{"".join(counts)}'
        f"{extra}{where}</div>"
    )
    text = f"<p>{_esc(description['description'])}</p>" if description["description"] else ""
    message = f"<p>{_message(description)}</p>" if _message(description) else ""
    inside = inherited or bool(description.get("optional_children"))
    table = _table(rows, inside) if rows else ""
    return f'<section class="cqc-section">{heading}{text}{message}{table}</section>'


def _sections(
    description: dict[str, Any], access: str, folder: str, inherited: bool, *, title: str | None = None
) -> str:
    """Render a collection's section followed by the sections of its sub-collections, depth first.

    Args:
        description: The collection's description.
        access: The expression that reaches the collection.
        folder: The collection's folder from the dataset root.
        inherited: Whether an ancestor is optional with all its contents.
        title: The heading text; the collection's name when None.

    Returns:
        The HTML of the sections.
    """
    inside = inherited or bool(description.get("optional_children"))
    children = description["children"] or []
    rows = [c for c in children if not _is_section(c)]
    parts = []
    if rows or title is None:
        parts.append(_section(description, title or description["name"], access, folder, inherited))
    for child in children:
        if _is_section(child):
            parts.append(_sections(child, _access(access, child), _folder(folder, child["path"]), inside))
    return "".join(parts)


def to_html(description: dict[str, Any]) -> str:
    """Render a description as a self-contained HTML fragment for docs pages and Jupyter.

    The page reads as a reference: one section per collection, headed by its name, the Python
    expression that reaches it (``ds.behavior.software_events``) and its folder, followed by a
    table of its streams (attribute, file, reader, description). Metadata files come first. When
    the description carries state (a loaded dataset), streams are tagged ``error`` or ``absent``
    and each section counts them; without state, everything shown comes from the contract
    classes alone. Fonts and colors follow the host page; all text is escaped and there is no
    JavaScript.

    Args:
        description: The output of ``describe()`` / ``describe_contract``.

    Returns:
        The HTML fragment: one ``<div class="cqc-tree">`` with a scoped ``<style>`` block.
    """
    facts = []
    if description.get("version") is not None:
        facts.append(f"Contract version {_esc(description['version'])}")
    if description["state"] is not None:
        errors, absent = _problems(description)
        facts.append(f"{errors} {'error' if errors == 1 else 'errors'}, {absent} absent")
    sub = f'<div class="cqc-sub">{"; ".join(facts)}</div>' if facts else ""
    best_effort = description.get("best_effort")
    caveat = f'<p class="cqc-absent">Loaded as best effort: {_esc(best_effort)}</p>' if best_effort else ""
    text = f"<p>{_esc(description['description'])}</p>" if description["description"] else ""
    guide = (
        '<p class="cqc-muted">Paths are relative to the dataset folder. '
        '<code class="cqc-access">ds</code> is the opened dataset.</p>'
    )
    head = (
        f'<div class="cqc-head"><div class="cqc-title">{_esc(description["name"])}</div>'
        f"{sub}{caveat}{text}{guide}</div>"
    )
    metadata = description.get("metadata")
    block = (
        ""
        if metadata is None
        else _sections(metadata, "ds.metadata", _folder("", metadata["path"]), False, title="Metadata")
    )
    root = _folder("", description["path"])
    if description["kind"] == "dynamic" and description["children"] is None:
        body = _section({**description, "children": [description], "description": None}, "Top level", "ds", root, False)
    else:
        body = _sections({**description, "description": None}, "ds", root, False, title="Top level")
    return f'<div class="cqc-tree"><style>{_CSS}</style>{head}{block}{body}</div>'
