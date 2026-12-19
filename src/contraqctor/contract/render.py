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
    ".cqc-tree{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:12px;line-height:1.5}"
    ".cqc-tree details{margin-left:1.4em}"
    ".cqc-tree>details{margin-left:0}"
    ".cqc-tree summary{cursor:pointer;white-space:nowrap}"
    ".cqc-tree .cqc-name{font-weight:bold}"
    ".cqc-tree .cqc-type{color:#2a7ab0}"
    ".cqc-tree .cqc-path{color:#5b6abf}"
    ".cqc-tree .cqc-fallback{color:#b8860b}"
    ".cqc-tree .cqc-note{opacity:.7}"
    ".cqc-tree .cqc-note-error,.cqc-tree .cqc-marker-error{color:#c0392b}"
    ".cqc-tree .cqc-marker-loaded{color:#2e8b57}"
    ".cqc-tree .cqc-marker-absent,.cqc-tree .cqc-marker-unloaded{opacity:.6}"
    ".cqc-tree .cqc-desc{margin:.1em 0 .1em 1.6em;font-style:italic;opacity:.8}"
    ".cqc-tree dl{margin:.1em 0 .2em 1.6em;display:grid;grid-template-columns:max-content auto;column-gap:1em}"
    ".cqc-tree dt{opacity:.7}"
    ".cqc-tree dd{margin:0}"
    ".cqc-tree .cqc-metadata{margin-bottom:.6em;padding-bottom:.4em;border-bottom:1px solid rgba(127,127,127,.4)}"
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
        Strings as they are, anything else as JSON.
    """
    return value if isinstance(value, str) else json.dumps(value)


def _html_props(description: dict[str, Any]) -> str:
    """Build the ``<dl>`` of ``settings``, ``details`` and ``state`` of a node (non-empty groups only).

    Args:
        description: The node's description.

    Returns:
        The HTML, or an empty string when every group is empty.
    """
    groups = []
    for group in ("settings", "details", "state"):
        values = description[group]
        if not values:
            continue
        inner = "".join(
            f"<dt>{html.escape(str(key))}</dt><dd>{html.escape(_value_text(value))}</dd>"
            for key, value in values.items()
        )
        groups.append(f"<dt>{group}</dt><dd><dl>{inner}</dl></dd>")
    return f'<dl class="cqc-props">{"".join(groups)}</dl>' if groups else ""


def _html_node(description: dict[str, Any], type_label: str | None = None) -> str:
    """Render one node and its children as nested ``<details>``.

    Args:
        description: The node's description.
        type_label: The type shown, instead of the one derived from the description.

    Returns:
        The HTML of the node.
    """
    summary = "".join(
        f'<span class="cqc-{role}">{html.escape(text)}</span>' if role else html.escape(text)
        for role, text in _line(description, ascii_only=False, type_label=type_label)
    )
    is_open = " open" if description["kind"] != "stream" else ""
    text = description["description"]
    desc = f'<p class="cqc-desc">{html.escape(text)}</p>' if text else ""
    children = "".join(_html_node(child) for child in description["children"] or [])
    body = f"{desc}{_html_props(description)}{children}"
    return f'<details class="cqc-node"{is_open}><summary>{summary}</summary>{body}</details>'


def to_html(description: dict[str, Any]) -> str:
    """Render a description as a self-contained HTML fragment.

    The fragment is one ``<div class="cqc-tree">`` with a scoped ``<style>`` block and nested
    ``<details>`` elements (collections open). Each summary matches the terminal line; expanding
    a node shows its settings, details and state. The dataset's ``metadata``, when present, is a
    separate ``<div class="cqc-metadata">`` block before the tree. All text is escaped; there is
    no JavaScript.

    Args:
        description: The output of ``describe()`` / ``describe_contract``.

    Returns:
        The HTML fragment.
    """
    metadata = description.get("metadata")
    block = (
        ""
        if metadata is None
        else f'<div class="cqc-metadata">{_html_node(metadata, _short_name(metadata["type"]))}</div>'
    )
    return f'<div class="cqc-tree"><style>{_CSS}</style>{block}{_html_node(description)}</div>'
