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
    # Theme: follows the host page (docs theme or notebook); one blue for the Python expressions.
    ".cqc-tree{--cqc-muted:color-mix(in srgb,currentColor 62%,transparent);"
    "--cqc-rule:color-mix(in srgb,currentColor 15%,transparent);--cqc-code:#3a78c4;"
    "--cqc-err:#c4402f;--cqc-warn:#a8770e;line-height:1.45;max-width:64rem}"
    # Undo host styling of details/summary/code (Material turns details into admonition boxes).
    ".cqc-tree details,.cqc-tree summary{border:0;border-radius:0;box-shadow:none;background:none;"
    "margin:0;padding:0;font-size:inherit;overflow:visible}"
    ".cqc-tree summary::after,.cqc-tree summary::-webkit-details-marker{display:none;content:none}"
    ".cqc-tree code{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:.88em;"
    "background:none;padding:0;border-radius:0;color:inherit;overflow-wrap:anywhere}"
    ".cqc-tree p{margin:0}"
    # Heading of the dataset.
    ".cqc-tree .cqc-head{margin:0 0 1.2em}"
    ".cqc-tree .cqc-title{font-size:1.35em;font-weight:650}"
    ".cqc-tree .cqc-sub{color:var(--cqc-muted)}"
    ".cqc-tree .cqc-head .cqc-desc{margin-top:.35em}"
    # Groups: a heading line with a rule, children indented behind a left rule.
    ".cqc-tree .cqc-group{margin:.5em 0 .2em}"
    ".cqc-tree .cqc-group>summary{cursor:pointer;list-style:none;display:flex;flex-wrap:wrap;"
    "align-items:baseline;gap:.15em .7em;padding:.45em 0 .35em;border-bottom:1px solid var(--cqc-rule)}"
    ".cqc-tree .cqc-group>summary::before{content:'\\25B8';display:inline-block;width:1em;"
    "color:var(--cqc-muted);margin-right:-.4em}"
    ".cqc-tree .cqc-group[open]>summary::before{content:'\\25BE'}"
    ".cqc-tree .cqc-group>summary:focus-visible{outline:2px solid var(--cqc-code);outline-offset:2px}"
    ".cqc-tree .cqc-gname{font-weight:650;font-size:1.06em}"
    ".cqc-tree .cqc-gwhere{margin-left:auto;display:flex;flex-wrap:wrap;align-items:baseline;gap:.15em .9em}"
    ".cqc-tree .cqc-group>.cqc-desc,.cqc-tree .cqc-group>.cqc-message,"
    ".cqc-tree .cqc-group>.cqc-settings{margin:.35em 0 0 1.35em}"
    ".cqc-tree .cqc-body{margin:.2em 0 0 .4em;padding-left:1.1em;border-left:2px solid var(--cqc-rule)}"
    # Rows: who it is and how to reach it | where it lives and what it loads as; then prose.
    ".cqc-tree .cqc-row{display:flex;flex-wrap:wrap;column-gap:1.5em;row-gap:.15em;padding:.55em 0;"
    "border-bottom:1px solid var(--cqc-rule)}"
    ".cqc-tree .cqc-id,.cqc-tree .cqc-where{flex:1 1 17em;min-width:0}"
    ".cqc-tree .cqc-id{display:flex;flex-wrap:wrap;align-items:baseline;align-content:flex-start;column-gap:.45em}"
    ".cqc-tree .cqc-where{display:flex;flex-direction:column}"
    ".cqc-tree .cqc-row>.cqc-desc,.cqc-tree .cqc-row>.cqc-message{flex:1 1 100%}"
    ".cqc-tree .cqc-name{font-weight:600}"
    ".cqc-tree .cqc-access{color:var(--cqc-code)}"
    ".cqc-tree .cqc-id .cqc-access{flex-basis:100%}"
    ".cqc-tree .cqc-else,.cqc-tree .cqc-what,.cqc-tree .cqc-count{color:var(--cqc-muted);font-size:.9em}"
    ".cqc-tree .cqc-desc{max-width:72ch}"
    # Tags and problems.
    ".cqc-tree .cqc-tag{font-size:.78em;color:var(--cqc-muted);border:1px solid var(--cqc-rule);"
    "border-radius:3px;padding:0 .4em;white-space:nowrap}"
    ".cqc-tree .cqc-error{color:var(--cqc-err);border-color:currentColor}"
    ".cqc-tree .cqc-absent{color:var(--cqc-warn);border-color:currentColor}"
    ".cqc-tree .cqc-message{color:var(--cqc-err);font-size:.9em;max-width:72ch;overflow-wrap:anywhere}"
    # Settings, closed by default.
    ".cqc-tree .cqc-settings{font-size:.85em;color:var(--cqc-muted)}"
    ".cqc-tree .cqc-settings>summary{cursor:pointer;width:max-content}"
    ".cqc-tree .cqc-settings dl{display:grid;grid-template-columns:max-content 1fr;gap:.1em 1em;margin:.3em 0 .2em .9em}"
    ".cqc-tree .cqc-settings dt{margin:0}"
    ".cqc-tree .cqc-settings dd{margin:0;overflow-wrap:anywhere;font-family:ui-monospace,Menlo,Consolas,monospace}"
    ".cqc-tree .cqc-metadata{margin-bottom:1.3em}"
    # Compact table for the children of a Harp device or a folder of cameras.
    ".cqc-tree .cqc-table{border-collapse:collapse;width:100%;font-size:.9em;margin:.3em 0 .6em;display:table}"
    ".cqc-tree .cqc-table th{text-align:left;font-weight:600;color:var(--cqc-muted);padding:.3em .8em .3em 0;"
    "border-bottom:1px solid var(--cqc-rule);background:none;min-width:0}"
    ".cqc-tree .cqc-table td{padding:.3em .8em .3em 0;border-top:1px solid var(--cqc-rule);vertical-align:top}"
    ".cqc-tree .cqc-table td:first-child,.cqc-tree .cqc-table td code{white-space:nowrap;overflow-wrap:normal}"
    ".cqc-tree .cqc-table td .cqc-tag{margin-left:.4em}"
    ".cqc-tree .cqc-table .cqc-message{display:block}"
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


def _join_path(folder: str, path: str | None) -> str:
    """Join a node's own path onto its parent's folder, relative to the dataset root.

    Args:
        folder: The parent's folder (``""`` at the root, else ending in ``/``).
        path: The node's own declared path, or None when it has none.

    Returns:
        The node's path from the dataset root.
    """
    return folder if path is None else folder + path


def _access(parent: str, description: dict[str, Any]) -> str:
    """Return the Python expression that reaches a node from the dataset.

    Args:
        parent: The expression that reaches the parent (``ds`` at the root).
        description: The node's description.

    Returns:
        ``ds.behavior.harp_behavior``, or ``ds.x["Name"]`` for a child without an attribute.
    """
    attribute = description.get("attribute")
    if attribute:
        return f"{parent}.{attribute}"
    return f'{parent}["{description["name"]}"]'


def _loads_as(description: dict[str, Any]) -> str:
    """Describe in plain words what a node is and what it loads as.

    Args:
        description: The node's description.

    Returns:
        For example ``Csv, loads as DataFrame``, ``Harp device, 41 registers`` or
        ``One Camera per match of *``.
    """
    reader = _short_name(description["type"])
    settings = description["settings"] or {}
    details = [_detail_note(k, v) for k, v in (description["details"] or {}).items()]
    if description["kind"] == "dynamic":
        factory = settings.get("factory")
        include = settings.get("include")
        if isinstance(factory, str):
            matches = ", ".join(include) if isinstance(include, list) and include else "*"
            made = _short_name(factory)
            text = f"One {made if made[:1].isupper() else 'stream'} per match of {matches}"
        elif reader == "HarpDevice":
            text = "Harp device"
        else:
            text = reader
    else:
        data_type = description["data_type"]
        model = settings.get("model")
        # What the stream loads as: its data type; the model only when there is no concrete data type
        # (SoftwareEvents has a per-record model but loads a DataFrame).
        loads = _short_name(data_type) if data_type else _short_name(model) if isinstance(model, str) else None
        if loads is None or loads == reader:
            text = reader
        elif reader == "MetadataFile":
            text = f"Loads as {loads}"
        else:
            text = f"{reader}, loads as {loads}"
    return ", ".join([text, *details])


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
    """Return the short tags shown after a name: status, optional, aliases.

    Args:
        description: The node's description.
        inherited: Whether an ancestor already shows ``optional, all contents`` (then a plain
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
        tags.append('<span class="cqc-tag">optional, all contents</span>')
    elif description["optional"] and not inherited:
        tags.append('<span class="cqc-tag">optional</span>')
    for alias in description["aliases"] or []:
        word = "deprecated name" if alias["deprecated"] else "also"
        tags.append(f'<span class="cqc-tag">{word}: {_esc(alias["name"])}</span>')
    return "".join(tags)


def _own_path(description: dict[str, Any], folder: str) -> str:
    """Return a node's path from the dataset root.

    A stream without a declared path (a Harp register) is shown at the file it resolved to,
    placed in its parent's folder.

    Args:
        description: The node's description.
        folder: The parent's folder from the dataset root.

    Returns:
        The path.
    """
    state = description["state"]
    if description["path"] is None and description["kind"] == "stream" and state and state["resolved_path"]:
        name = state["resolved_path"].replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
        if not folder.rstrip("/").endswith(name):
            return folder + name
    return _join_path(folder, description["path"])


def _file_html(description: dict[str, Any], folder: str) -> str:
    """Return the path cell of a node: its path from the dataset root and any fallbacks.

    Args:
        description: The node's description.
        folder: The parent's folder from the dataset root.

    Returns:
        The HTML of the path cell.
    """
    settings = description["settings"] or {}
    if description["path"] is None and description["kind"] == "dynamic" and settings.get("include"):
        shown = folder + ", ".join(settings["include"])
    else:
        shown = _own_path(description, folder)
        if description["kind"] != "stream" and shown and not shown.endswith("/"):
            shown += "/"
    parts = [f'<code class="cqc-file">{_esc(shown or "./")}</code>']
    fallbacks = (description["path_candidates"] or [])[1:]
    if fallbacks:
        names = ", ".join(_esc(c) for c in fallbacks)
        parts.append(f'<span class="cqc-else">else {names}</span>')
    return "".join(parts)


def _extra_html(description: dict[str, Any]) -> str:
    """Return what sits under a row or group heading: description, error, settings.

    Args:
        description: The node's description.

    Returns:
        The HTML (possibly empty).
    """
    parts: list[str] = []
    if description["description"]:
        parts.append(f'<p class="cqc-desc">{_esc(description["description"])}</p>')
    state = description["state"]
    if state is not None and state["error"]:
        error = state["error"]
        parts.append(f'<p class="cqc-message">{_esc(error["type"])}: {_esc(error["message"])}</p>')
    return "".join(parts)


def _settings_html(description: dict[str, Any]) -> str:
    """Return a closed ``Settings`` toggle listing a node's settings (empty when it has none).

    Args:
        description: The node's description.

    Returns:
        The HTML (possibly empty).
    """
    settings = {k: v for k, v in (description["settings"] or {}).items() if k not in ("factory", "include")}
    if not settings:
        return ""
    rows = "".join(f"<dt>{_esc(k)}</dt><dd>{_esc(_value_text(v))}</dd>" for k, v in settings.items())
    return f'<details class="cqc-settings"><summary>Settings</summary><dl>{rows}</dl></details>'


def _row_html(description: dict[str, Any], folder: str, parent: str, inherited: bool = False) -> str:
    """Render a stream (or a dynamic collection without loaded children) as one row.

    Args:
        description: The node's description.
        folder: The parent's folder from the dataset root.
        parent: The expression that reaches the parent.
        inherited: Whether an ancestor is optional with all its contents.

    Returns:
        The HTML of the row.
    """
    access = _access(parent, description)
    return (
        '<div class="cqc-row">'
        f'<div class="cqc-id"><span class="cqc-name">{_esc(description["name"])}</span>{_tags(description, inherited)}'
        f'<code class="cqc-access">{_esc(access)}</code></div>'
        f'<div class="cqc-where">{_file_html(description, folder)}'
        f'<span class="cqc-what">{_esc(_loads_as(description))}</span>{_settings_html(description)}</div>'
        f"{_extra_html(description)}</div>"
    )


def _table_html(children: list[dict[str, Any]], folder: str, inherited: bool) -> str:
    """Render the leaf children of a dynamic collection (Harp registers, cameras) as a compact table.

    Args:
        children: The child descriptions (none of them with children of their own).
        folder: The collection's folder from the dataset root.
        inherited: Whether an ancestor is optional with all its contents.

    Returns:
        The HTML table.
    """
    # One column per detail (``address`` for Harp registers), in first-seen order.
    keys = list(dict.fromkeys(key for child in children for key in (child["details"] or {})))
    rows = []
    for child in children:
        attribute = child.get("attribute")
        access = f".{attribute}" if attribute else f'["{child["name"]}"]'
        path = _own_path(child, folder)
        file = path[len(folder) :] if path.startswith(folder) else path
        note = _esc(child["description"] or "")
        state = child["state"]
        if state is not None and state["error"]:
            error = state["error"]
            note += f'<span class="cqc-message">{_esc(error["type"])}: {_esc(error["message"])}</span>'
        rows.append(
            f'<tr><td><span class="cqc-name">{_esc(child["name"])}</span>{_tags(child, inherited)}</td>'
            f'<td><code class="cqc-access">{_esc(access)}</code></td><td><code>{_esc(file)}</code></td>'
            + "".join(f"<td>{_esc(_value_text((child['details'] or {}).get(key)))}</td>" for key in keys)
            + f"<td>{note}</td></tr>"
        )
    titles = "".join(f"<th>{_esc(key.replace('_', ' ').capitalize())}</th>" for key in keys)
    head = f"<tr><th>Name</th><th>Attribute</th><th>File</th>{titles}<th>Description</th></tr>"
    return f'<table class="cqc-table"><thead>{head}</thead><tbody>{"".join(rows)}</tbody></table>'


def _children_html(description: dict[str, Any], folder: str, access: str, inherited: bool) -> str:
    """Render the children of a node: a table for a dynamic collection's leaves, else rows and groups.

    Args:
        description: The parent's description.
        folder: The parent's own folder from the dataset root.
        access: The expression that reaches the parent.
        inherited: Whether an ancestor is optional with all its contents.

    Returns:
        The HTML of the children.
    """
    children = description["children"] or []
    inside = inherited or bool(description.get("optional_children"))
    if description["kind"] != "dynamic":
        return "".join(_node_html(child, folder, access, inside) for child in children)
    leaves = [c for c in children if c["children"] is None or c["kind"] == "stream"]
    groups = [c for c in children if c["children"] is not None and c["kind"] != "stream"]
    table = _table_html(leaves, folder, inside) if leaves else ""
    return table + "".join(_group_html(c, folder, access, inside) for c in groups)


def _group_html(description: dict[str, Any], folder: str, parent: str, inherited: bool = False) -> str:
    """Render a collection (or a loaded dynamic collection) as a collapsible group.

    Collections start open; loaded dynamic collections (Harp registers, camera folders) start
    closed, since they can hold many children, and list their leaf children as a table.

    Args:
        description: The node's description.
        folder: The parent's folder from the dataset root.
        parent: The expression that reaches the parent.
        inherited: Whether an ancestor is optional with all its contents.

    Returns:
        The HTML of the group and its children.
    """
    access = _access(parent, description)
    own = _join_path(folder, description["path"])
    inner_folder = own if not own or own.endswith("/") else own + "/"
    errors, absent = _problems(description)
    counts = []
    if errors:
        counts.append(f'<span class="cqc-count cqc-error">{errors} {"error" if errors == 1 else "errors"}</span>')
    if absent:
        counts.append(f'<span class="cqc-count">{absent} absent</span>')
    children = description["children"] or []
    count = f'<span class="cqc-count">{len(children)} {"item" if len(children) == 1 else "items"}</span>'
    is_open = " open" if description["kind"] == "collection" else ""
    body = _children_html(description, inner_folder, access, inherited)
    return (
        f'<details class="cqc-group"{is_open}><summary>'
        f'<span class="cqc-gname">{_esc(description["name"])}</span>{_tags(description, inherited)}'
        f'<code class="cqc-access">{_esc(access)}</code>'
        f'<span class="cqc-gwhere">{_file_html(description, folder)}{count}{"".join(counts)}</span>'
        f'</summary>{_extra_html(description)}{_settings_html(description)}<div class="cqc-body">{body}</div></details>'
    )


def _node_html(description: dict[str, Any], folder: str, parent: str, inherited: bool = False) -> str:
    """Render a node as a group (when it has children) or a row.

    Args:
        description: The node's description.
        folder: The parent's folder from the dataset root.
        parent: The expression that reaches the parent.
        inherited: Whether an ancestor is optional with all its contents.

    Returns:
        The HTML of the node.
    """
    if description["children"] is not None and description["kind"] != "stream":
        return _group_html(description, folder, parent, inherited)
    return _row_html(description, folder, parent, inherited)


def to_html(description: dict[str, Any]) -> str:
    """Render a description as a self-contained HTML fragment for docs pages and Jupyter.

    The page reads as a reference: one row per stream with its name, the Python expression
    that reaches it (``ds.behavior.harp_behavior``), its path from the dataset root and what it
    loads as, followed by its description. Collections are collapsible groups, metadata files
    come first, and when the description carries state, errors and absent streams are tagged
    and counted on every group. Fonts and colors follow the host page; all text is escaped and
    there is no JavaScript.

    Args:
        description: The output of ``describe()`` / ``describe_contract``.

    Returns:
        The HTML fragment: one ``<div class="cqc-tree">`` with a scoped ``<style>`` block.
    """
    title = f'<div class="cqc-title">{_esc(description["name"])}</div>'
    facts = []
    if description.get("version") is not None:
        facts.append(f"Contract version {_esc(description['version'])}")
    if description.get("best_effort"):
        facts.append(f'<span class="cqc-absent">Loaded as best effort: {_esc(description["best_effort"])}</span>')
    errors, absent = _problems(description)
    if description["state"] is not None:
        facts.append(f"{errors} {'error' if errors == 1 else 'errors'}, {absent} absent")
    sub = f'<div class="cqc-sub">{"; ".join(facts)}</div>' if facts else ""
    desc = f'<p class="cqc-desc">{_esc(description["description"])}</p>' if description["description"] else ""
    head = f'<div class="cqc-head">{title}{sub}{desc}</div>'
    metadata = description.get("metadata")
    block = "" if metadata is None else f'<div class="cqc-metadata">{_group_html(metadata, "", "ds")}</div>'
    root_folder = _join_path("", description["path"])
    root_folder = root_folder if not root_folder or root_folder.endswith("/") else root_folder + "/"
    body = _children_html(description, root_folder, "ds", False)
    return f'<div class="cqc-tree"><style>{_CSS}</style>{head}{block}{body}</div>'
