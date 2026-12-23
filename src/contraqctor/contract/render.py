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
    ".cqc-tree{--cqc-muted:color-mix(in srgb,currentColor 58%,transparent);"
    "--cqc-rule:color-mix(in srgb,currentColor 16%,transparent);--cqc-code:#2f6db3;"
    "--cqc-err:#c4402f;--cqc-warn:#a8770e;line-height:1.55}"
    ".cqc-tree code{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:.9em;"
    "background:none;padding:0;border-radius:0;color:inherit;word-break:normal;overflow-wrap:anywhere}"
    ".cqc-tree p{margin:0}"
    # Undo host styling of details/summary (Material turns them into admonition boxes with icons).
    ".cqc-tree details.cqc-d{display:block;border:0;border-radius:0;box-shadow:none;background:none;"
    "margin:0;padding:0;font-size:inherit;overflow:visible}"
    ".cqc-tree details.cqc-d>summary.cqc-s{display:flex;flex-wrap:wrap;align-items:baseline;gap:0 .6em;"
    "list-style:none;cursor:pointer;margin:0;padding:.15em .3em;border:0;border-radius:3px;background:none;"
    "font-weight:inherit;font-size:inherit;color:inherit;min-height:0}"
    ".cqc-tree details.cqc-d>summary.cqc-s::before,.cqc-tree details.cqc-d>summary.cqc-s::after,"
    ".cqc-tree details.cqc-d[open]>summary.cqc-s::after{content:none!important;display:none!important}"
    ".cqc-tree details.cqc-d>summary.cqc-s::-webkit-details-marker{display:none}"
    ".cqc-tree details.cqc-d>summary.cqc-s:hover{background:color-mix(in srgb,currentColor 6%,transparent)}"
    ".cqc-tree details.cqc-d>summary.cqc-s:focus-visible{outline:2px solid var(--cqc-code);outline-offset:1px}"
    ".cqc-tree .cqc-m{display:inline-block;width:.9em;color:var(--cqc-muted)}"
    ".cqc-tree .cqc-m::before{content:'\\25B8'}"
    ".cqc-tree details.cqc-d[open]>summary>.cqc-m::before{content:'\\25BE'}"
    # One line per node: name, type, file; collections also show their folder and counts.
    ".cqc-tree .cqc-name{font-weight:600}"
    # Collections stand apart from streams: a gap above, a larger name and a rule under the line.
    ".cqc-tree .cqc-group{margin-top:.55em}"
    ".cqc-tree .cqc-kids>.cqc-group:first-child{margin-top:.15em}"
    ".cqc-tree details.cqc-group>summary.cqc-s{border-bottom:1px solid var(--cqc-rule);border-radius:3px 3px 0 0}"
    ".cqc-tree .cqc-group>summary .cqc-name{font-weight:650;font-size:1.05em}"
    ".cqc-tree .cqc-group+.cqc-leaf{margin-top:.4em}"
    ".cqc-tree .cqc-type,.cqc-tree .cqc-muted{color:var(--cqc-muted)}"
    ".cqc-tree .cqc-file{color:var(--cqc-muted)}"
    # Children sit behind a thin guide line.
    ".cqc-tree .cqc-kids{margin:.15em 0 .4em .72em;padding-left:1.05em;border-left:1px solid var(--cqc-rule)}"
    # What opens under a stream: its description, then a short list of facts.
    ".cqc-tree .cqc-info{margin:.15em 0 .5em 1.5em;padding:.45em .8em;border-left:2px solid var(--cqc-rule);"
    "max-width:52rem}"
    ".cqc-tree .cqc-gdesc{margin:.25em 0 .2em 1.5em;color:var(--cqc-muted);max-width:52rem}"
    ".cqc-tree .cqc-info>p{margin:0 0 .35em}"
    ".cqc-tree .cqc-facts{display:grid;grid-template-columns:max-content minmax(0,1fr);gap:.1em 1.2em;margin:0;"
    "font-size:.92em}"
    ".cqc-tree .cqc-facts dt{color:var(--cqc-muted);margin:0}"
    ".cqc-tree .cqc-facts dd{margin:0}"
    ".cqc-tree .cqc-access{color:var(--cqc-code)}"
    # Tags and problems.
    ".cqc-tree .cqc-tag{font-size:.78em;color:var(--cqc-muted);border:1px solid var(--cqc-rule);"
    "border-radius:3px;padding:0 .4em;white-space:nowrap}"
    ".cqc-tree .cqc-error{color:var(--cqc-err);border-color:currentColor}"
    ".cqc-tree .cqc-absent{color:var(--cqc-warn);border-color:currentColor}"
    ".cqc-tree .cqc-message{color:var(--cqc-err);overflow-wrap:anywhere}"
    ".cqc-tree .cqc-head{margin:0 0 .8em}"
    ".cqc-tree .cqc-head p{margin-top:.25em}"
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


def _metadata_model(description: dict[str, Any]) -> str | None:
    """Return the model a metadata file loads into, which is what its line shows instead of ``MetadataFile``.

    Args:
        description: The node's description.

    Returns:
        The model's class name (``Session``), or None when the node is not a metadata file with a model.
    """
    model = (description["settings"] or {}).get("model")
    if _short_name(description["type"]) == "MetadataFile" and isinstance(model, str):
        return _short_name(model)
    return None


def _type_label(description: dict[str, Any]) -> str:
    """Return the type shown for a node.

    Collections show ``Collection`` (or ``Dataset v<version>``); other streams show their class
    name, followed by ``[Model]`` / ``[Factory]`` when a ``model`` or ``factory`` setting names a class;
    a metadata file shows only its model (``Session``).

    Args:
        description: The node's description.

    Returns:
        The label.
    """
    if description["kind"] == "collection":
        return f"Dataset v{description['version']}" if "version" in description else "Collection"
    model = _metadata_model(description)
    if model is not None:
        return model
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
    ) -> None:
        super().__init__(label, guide_style="dim")
        self._description = description
        self._ascii_only = ascii_only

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
        yield from super().__rich_console__(console, options)


def to_rich(description: dict[str, Any], *, ascii_only: bool = False) -> rich.tree.Tree:
    """Build a ``rich`` tree from a description.

    Markers: loaded ``●``, absent ``○``, error ``✖``, not loaded ``·`` (ASCII: ``+ o x .``).
    The dataset's ``metadata`` (when the description has one) is drawn as the dataset's first
    child, since it is reached as ``ds.metadata``.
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

    tree = _ContractTree(label(description), description=description, ascii_only=ascii_only)
    # The metadata is reached as ``ds.metadata``, so it is drawn as the dataset's first child.
    metadata = description.get("metadata")
    if metadata is not None:
        add_children(tree.add(label(metadata, _short_name(metadata["type"]))), metadata)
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
    """Say in plain words what reads a node and what it loads as.

    Args:
        description: The node's description.

    Returns:
        For example ``Csv, loads as DataFrame``, ``Harp device`` or ``MapFromPaths, one Camera per match``.
    """
    reader = _short_name(description["type"])
    settings = description["settings"] or {}
    if description["kind"] == "dynamic":
        factory = settings.get("factory")
        if reader == "HarpDevice":
            return "Harp device"
        if isinstance(factory, str):
            made = _short_name(factory)
            return f"{reader}, one {made if made[:1].isupper() else 'stream'} per match"
        return reader
    data_type = description["data_type"]
    model = settings.get("model")
    loads = _short_name(data_type) if data_type else _short_name(model) if isinstance(model, str) else None
    return reader if loads is None or loads == reader else f"{reader}, loads as {loads}"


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


def _facts(description: dict[str, Any], access: str, folder: str) -> str:
    """Return what opens under a node: its description, error and a short list of facts.

    Args:
        description: The node's description.
        access: The expression that reaches the node.
        folder: The parent's folder from the dataset root.

    Returns:
        The HTML of the panel.
    """
    rows = [("Python", f'<code class="cqc-access">{_esc(access)}</code>')]
    file = _file(description)
    if file or folder:
        rows.append(("Path", f"<code>{_esc(folder + file or './')}</code>"))
    fallbacks = (description["path_candidates"] or [])[1:]
    if fallbacks:
        rows.append(("Else", ", ".join(f"<code>{_esc(c)}</code>" for c in fallbacks)))
    rows.append(("Reader", _esc(_reader(description))))
    for key, value in (description["details"] or {}).items():
        rows.append((key.replace("_", " ").capitalize(), _esc(_value_text(value))))
    skip = ("factory", "include") if description["kind"] == "dynamic" else ()
    # Simple settings only: an unset value or a nested object is noise in a reference page.
    for key, value in (description["settings"] or {}).items():
        if key not in skip and value is not None and not isinstance(value, (dict, list)):
            rows.append((key.replace("_", " "), f"<code>{_esc(_value_text(value))}</code>"))
    text = f"<p>{_esc(description['description'])}</p>" if description["description"] else ""
    message = _message(description)
    error = f"<p>{message}</p>" if message else ""
    facts = "".join(f"<dt>{_esc(k)}</dt><dd>{v}</dd>" for k, v in rows)
    return f'<div class="cqc-info">{text}{error}<dl class="cqc-facts">{facts}</dl></div>'


def _node(description: dict[str, Any], parent: str, folder: str, inherited: bool = False, *, root: bool = False) -> str:
    """Render a node as one collapsible line, with its children (if any) beneath it.

    Collections start open and show their children; streams start closed and open onto their
    description and facts. Dynamic collections whose children are loaded (Harp registers,
    camera folders) start closed.

    Args:
        description: The node's description.
        parent: The expression that reaches the parent (``ds`` at the root).
        folder: The parent's folder from the dataset root (``""`` at the root, else ending in ``/``).
        inherited: Whether an ancestor is optional with all its contents.
        root: Whether the node is the dataset itself (reached as ``parent``).

    Returns:
        The HTML of the node.
    """
    access = parent if root else _access(parent, description)
    children = description["children"]
    has_children = children is not None and description["kind"] != "stream"
    file = _file(description)
    line = [
        '<span class="cqc-m" aria-hidden="true"></span>',
        f'<span class="cqc-name">{_esc(description["name"])}</span>',
    ]
    kind = _metadata_model(description) or _short_name(description["type"])
    if kind != description["name"]:
        line.append(f'<span class="cqc-type">{_esc(kind)}</span>')
    if file:
        line.append(f'<code class="cqc-file">{_esc(file)}</code>')
    line.append(_tags(description, inherited))
    # Hovering a line shows the description, so it can be read without opening the node.
    tip = f' title="{_esc(description["description"])}"' if description["description"] else ""
    if not has_children:
        return f'<details class="cqc-d cqc-leaf"><summary class="cqc-s"{tip}>{"".join(line)}</summary>{_facts(description, access, folder)}</details>'
    errors, absent = _problems(description)
    line.append(f'<span class="cqc-muted">{len(children)} {"item" if len(children) == 1 else "items"}</span>')
    if errors:
        line.append(f'<span class="cqc-tag cqc-error">{errors} {"error" if errors == 1 else "errors"}</span>')
    if absent:
        line.append(f'<span class="cqc-tag cqc-absent">{absent} absent</span>')
    inside = inherited or bool(description.get("optional_children"))
    inner = _folder(folder, description["path"])
    kids = "".join(_node(child, access, inner, inside) for child in children)
    is_open = " open" if description["kind"] == "collection" else ""
    text = f'<p class="cqc-gdesc">{_esc(description["description"])}</p>' if description["description"] else ""
    if _message(description):
        text += f'<p class="cqc-gdesc">{_message(description)}</p>'
    return (
        f'<details class="cqc-d cqc-group"{is_open}><summary class="cqc-s"{tip}>{"".join(line)}</summary>'
        f'{text}<div class="cqc-kids">{kids}</div></details>'
    )


def to_html(description: dict[str, Any]) -> str:
    """Render a description as a self-contained HTML fragment for docs pages and Jupyter.

    A tree with one line per stream (name, type, file and tags). Collections start open; every
    stream can be opened to show its description, the Python expression that reaches it
    (``ds.behavior.harp_behavior``), its path from the dataset root, fallbacks, reader and
    settings. The metadata is the dataset's first child (``ds.metadata``). A contract class renders without state (what a docs
    build sees); a loaded dataset adds error and absent tags and counts on every collection.
    Fonts and colors follow the host page; all text is escaped and there is no JavaScript.

    Args:
        description: The output of ``describe()`` / ``describe_contract``.

    Returns:
        The HTML fragment: one ``<div class="cqc-tree">`` with a scoped ``<style>`` block.
    """
    # The metadata is reached as ``ds.metadata``, so it is drawn as the dataset's first child.
    metadata = description.get("metadata")
    if metadata is not None:
        description = {**description, "children": [metadata, *(description["children"] or [])]}
    facts = []
    if description.get("version") is not None:
        facts.append(f"Contract version {_esc(description['version'])}")
    if description["state"] is not None:
        errors, absent = _problems(description)
        facts.append(f"{errors} {'error' if errors == 1 else 'errors'}, {absent} absent")
    best_effort = description.get("best_effort")
    if best_effort:
        facts.append(f'<span class="cqc-absent">loaded as best effort: {_esc(best_effort)}</span>')
    head = f'<div class="cqc-head cqc-muted">{"; ".join(facts)}</div>' if facts else ""
    tree = _node(description, "ds", "", root=True)
    return f'<div class="cqc-tree"><style>{_CSS}</style>{head}{tree}</div>'
