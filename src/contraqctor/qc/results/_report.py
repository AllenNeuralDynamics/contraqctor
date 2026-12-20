"""Render a ``contraqctor_qc`` results folder as a self-contained HTML page.

The page holds the summary counts, the session and rig identity, and every result
grouped by group then suite. ``image/*`` artifacts are embedded as ``data:`` URIs;
other artifacts are linked by file name. The page loads no external resources.
"""

import base64
import json
import os
import typing as t
from pathlib import Path

import jinja2

from ._model import Artifact, MetricSpec, ResultEntry, ResultsFile
from ._reader import _results_root, artifact_bytes, read_results

__all__ = ["render_report"]

TEMPLATE_NAME = "results_report.html"
_TEMPLATE_DIR = Path(__file__).parent.parent / "templates"
_STATUSES = ("passed", "failed", "warning", "skipped", "error")
_ArtifactViewer = t.Callable[[Artifact], dict[str, t.Any]]
_IDENTITY = (("Subject", "session", "subject"), ("Session", "session", "session_name"), ("Rig", "rig", "rig_name"))


def _identity(results_file: ResultsFile) -> list[tuple[str, str]]:
    """Return the session and rig identity fields that are present.

    Args:
        results_file: The results file.

    Returns:
        ``(label, value)`` pairs for the subject, session name, rig name and date, in that order.
    """
    sources = {"session": results_file.session or {}, "rig": results_file.rig or {}}
    fields = [(label, sources[source].get(key)) for label, source, key in _IDENTITY]
    fields.append(("Date", sources["session"].get("date")))
    return [(label, str(value)) for label, value in fields if value not in (None, "")]


def _expected_range(spec: t.Optional[MetricSpec]) -> str:
    """Format the expected range of a metric.

    Args:
        spec: The metric spec, if any.

    Returns:
        str: ``"min – max"``, ``"≥ min"``, ``"≤ max"`` or an empty string.
    """
    if spec is None or (spec.min is None and spec.max is None):
        return ""
    if spec.max is None:
        return f"≥ {spec.min:g}"
    if spec.min is None:
        return f"≤ {spec.max:g}"
    return f"{spec.min:g} – {spec.max:g}"


def _relative_href(target: Path, output: Path) -> t.Optional[str]:
    """Return the ``/``-separated path of ``target`` relative to the folder of ``output``.

    Args:
        target: The linked file.
        output: The HTML file being written.

    Returns:
        The relative path, or ``None`` when there is none (for example on another drive).
    """
    try:
        return Path(os.path.relpath(target, output.parent)).as_posix()
    except ValueError:
        return None


def _artifact_view(root: t.Any, artifact: Artifact, output: Path, assets_dir: t.Optional[Path]) -> dict[str, t.Any]:
    """Describe how an artifact is shown: embedded image or link to its file.

    Args:
        root: The ``contraqctor_qc`` folder.
        artifact: The artifact.
        output: The HTML file being written.
        assets_dir: Folder to copy non-image artifacts to and link from there, or ``None``
            to link them in ``root``.

    Returns:
        dict: ``name``, ``file_name`` and either ``data_uri`` (images) or ``href`` (other
        files, ``None`` when no relative link can be made).
    """
    file_name = artifact.path.rsplit("/", 1)[-1]
    view: dict[str, t.Any] = {"name": artifact.name, "file_name": file_name, "data_uri": None, "href": None}
    if artifact.media_type.startswith("image/"):
        encoded = base64.b64encode(artifact_bytes(root, artifact)).decode("ascii")
        view["data_uri"] = f"data:{artifact.media_type};base64,{encoded}"
    elif assets_dir is not None:
        assets_dir.mkdir(parents=True, exist_ok=True)
        (assets_dir / file_name).write_bytes(artifact_bytes(root, artifact))
        view["href"] = _relative_href(assets_dir / file_name, output)
    elif isinstance(root, Path):
        view["href"] = _relative_href(root.joinpath(*artifact.path.split("/")), output)
    return view


def _entry_view(entry: ResultEntry, view_artifact: t.Optional[_ArtifactViewer]) -> dict[str, t.Any]:
    """Build the template values of one result.

    Args:
        entry: The result.
        view_artifact: Describes how each artifact is shown, or ``None`` to leave artifacts out.

    Returns:
        dict: The result and its formatted metrics, tables, artifacts and data.
    """
    metrics = []
    for name, value in entry.metrics.items():
        spec = entry.metric_specs.get(name)
        metrics.append(
            {"name": name, "value": value, "unit": (spec.unit or "") if spec else "", "range": _expected_range(spec)}
        )
    tables = []
    for name, rows in entry.tables.items():
        columns: list[str] = []
        for row in rows:
            columns.extend(column for column in row if column not in columns)
        tables.append({"name": name, "columns": columns, "rows": rows})
    artifacts = [view_artifact(a) for a in entry.artifacts] if view_artifact is not None else []
    return {
        "entry": entry,
        "metrics": metrics,
        "tables": tables,
        "images": [a for a in artifacts if a["data_uri"]],
        "files": [a for a in artifacts if not a["data_uri"]],
        "data": None if entry.data is None else json.dumps(entry.data, indent=2, default=str),
    }


def _groups(
    results_file: ResultsFile, default_group_name: str, view_artifact: t.Optional[_ArtifactViewer]
) -> list[dict[str, t.Any]]:
    """Group the results by group then suite, keeping their order of first appearance.

    Args:
        results_file: The results file.
        default_group_name: Name shown for results without a group.
        view_artifact: Describes how each artifact is shown, or ``None`` to leave artifacts out.

    Returns:
        list[dict]: Groups with ``name``, ``counts`` and ``suites`` (each with ``name``,
        ``path`` and ``results``).
    """
    groups: dict[t.Optional[str], dict[str, t.Any]] = {}
    for entry in results_file.results:
        group = groups.setdefault(
            entry.group,
            {"name": entry.group or default_group_name, "counts": dict.fromkeys(_STATUSES, 0), "suites": {}},
        )
        group["counts"][entry.status] += 1
        suite = group["suites"].setdefault(
            entry.suite, {"name": entry.suite.rsplit(".", 1)[-1], "path": entry.suite, "results": []}
        )
        suite["results"].append(_entry_view(entry, view_artifact))
    return [{**group, "suites": list(group["suites"].values())} for group in groups.values()]


def render_report(
    folder: t.Any,
    output: t.Union[str, os.PathLike],
    *,
    title: str = "Test Results Report",
    default_group_name: str = "Ungrouped",
    template_dir: t.Optional[t.Union[str, os.PathLike]] = None,
    render_message: bool = True,
    render_description: bool = True,
    render_traceback: bool = True,
    render_context: bool = True,
    render_artifacts: bool = True,
    assets_dir: t.Optional[t.Union[str, os.PathLike]] = None,
) -> Path:
    """Render the results of a ``contraqctor_qc`` folder as one self-contained HTML page.

    Args:
        folder: The ``contraqctor_qc`` folder or its parent: a ``str``, ``os.PathLike``
            or pathlib-like object (for example a ``UPath``).
        output: The HTML file to write.
        title: Title of the page.
        default_group_name: Name shown for results without a group.
        template_dir: Folder holding a custom ``results_report.html`` template. Defaults to
            the template shipped with contraqctor. The template receives ``title``,
            ``results_file`` (the :class:`ResultsFile`), ``summary`` (``(status, count)``
            pairs), ``total``, ``identity`` (``(label, value)`` pairs), ``groups`` (each with
            ``name``, ``counts`` and ``suites``; each suite with ``name``, ``path`` and
            ``results``; each result with ``entry``, ``metrics``, ``tables``, ``images``,
            ``files`` and ``data``) and the ``render_*`` flags below.
        render_message: Whether to show the result messages.
        render_description: Whether to show the test descriptions.
        render_traceback: Whether to show the error tracebacks.
        render_context: Whether to show the metrics, tables and other data of each result.
        render_artifacts: Whether to show the artifacts (images embedded, other files linked).
        assets_dir: Folder to copy non-image artifacts to, linked from the page. ``None``
            links them inside ``folder``. Links are relative to the folder of ``output``;
            an artifact with no relative path (for example on another drive) is shown by
            file name without a link.

    Returns:
        Path: The HTML file written.

    Raises:
        FileNotFoundError: If no ``results.json`` is found, or ``template_dir`` holds no
            ``results_report.html``.
        ValueError: If the results have an unsupported ``format_version`` or an artifact
            path escapes the ``contraqctor_qc`` folder.
    """
    output = Path(output)
    root = _results_root(folder)
    results_file = read_results(root)
    env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(str(template_dir if template_dir is not None else _TEMPLATE_DIR)),
        autoescape=True,
    )
    try:
        template = env.get_template(TEMPLATE_NAME)
    except jinja2.TemplateNotFound as error:
        raise FileNotFoundError(
            f"No {TEMPLATE_NAME} template in {template_dir}; a custom template_dir must hold one. "
            "See the render_report docstring for the template variables."
        ) from error
    view_artifact: t.Optional[_ArtifactViewer] = None
    if render_artifacts:
        copy_dir = Path(assets_dir) if assets_dir is not None else None

        def view_artifact(artifact: Artifact) -> dict[str, t.Any]:
            """Describe one artifact of this report.

            Args:
                artifact: The artifact.

            Returns:
                dict: See :func:`_artifact_view`.
            """
            return _artifact_view(root, artifact, output, copy_dir)

    html = template.render(
        title=title,
        results_file=results_file,
        summary=[(status, getattr(results_file.summary, status)) for status in _STATUSES],
        total=len(results_file.results),
        identity=_identity(results_file),
        groups=_groups(results_file, default_group_name, view_artifact),
        render_message=render_message,
        render_description=render_description,
        render_traceback=render_traceback,
        render_context=render_context,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")
    return output
