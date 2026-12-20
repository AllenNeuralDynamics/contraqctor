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


def _artifact_view(root: t.Any, artifact: Artifact, output: Path) -> dict[str, t.Any]:
    """Describe how an artifact is shown: embedded image or link to its file.

    Args:
        root: The ``contraqctor_qc`` folder.
        artifact: The artifact.
        output: The HTML file being written.

    Returns:
        dict: ``name``, ``path`` and either ``data_uri`` (images) or ``href`` (other files,
        ``None`` when no relative link can be made).
    """
    view: dict[str, t.Any] = {"name": artifact.name, "path": artifact.path, "data_uri": None, "href": None}
    if artifact.media_type.startswith("image/"):
        encoded = base64.b64encode(artifact_bytes(root, artifact)).decode("ascii")
        view["data_uri"] = f"data:{artifact.media_type};base64,{encoded}"
        return view
    if isinstance(root, Path):
        try:
            relative = os.path.relpath(root.joinpath(*artifact.path.split("/")), output.parent)
            view["href"] = Path(relative).as_posix()
        except ValueError:
            pass
    return view


def _entry_view(root: t.Any, entry: ResultEntry, output: Path, render_artifacts: bool) -> dict[str, t.Any]:
    """Build the template values of one result.

    Args:
        root: The ``contraqctor_qc`` folder.
        entry: The result.
        output: The HTML file being written.
        render_artifacts: Whether to include the artifacts.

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
    artifacts = [_artifact_view(root, a, output) for a in entry.artifacts] if render_artifacts else []
    return {
        "entry": entry,
        "metrics": metrics,
        "tables": tables,
        "images": [a for a in artifacts if a["data_uri"]],
        "files": [a for a in artifacts if not a["data_uri"]],
        "data": None if entry.data is None else json.dumps(entry.data, indent=2, default=str),
    }


def _groups(
    root: t.Any, results_file: ResultsFile, output: Path, default_group_name: str, render_artifacts: bool
) -> list[dict[str, t.Any]]:
    """Group the results by group then suite, keeping their order of first appearance.

    Args:
        root: The ``contraqctor_qc`` folder.
        results_file: The results file.
        output: The HTML file being written.
        default_group_name: Name shown for results without a group.
        render_artifacts: Whether to include the artifacts.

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
        suite["results"].append(_entry_view(root, entry, output, render_artifacts))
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
) -> Path:
    """Render the results of a ``contraqctor_qc`` folder as one self-contained HTML page.

    Args:
        folder: The ``contraqctor_qc`` folder or its parent: a ``str``, ``os.PathLike``
            or pathlib-like object (for example a ``UPath``).
        output: The HTML file to write.
        title: Title of the page.
        default_group_name: Name shown for results without a group.
        template_dir: Folder holding a custom ``results_report.html`` template. Defaults to
            the template shipped with contraqctor.
        render_message: Whether to show the result messages.
        render_description: Whether to show the test descriptions.
        render_traceback: Whether to show the error tracebacks.
        render_context: Whether to show the metrics, tables and other data of each result.
        render_artifacts: Whether to show the artifacts (images embedded, other files linked).

    Returns:
        Path: The HTML file written.

    Raises:
        FileNotFoundError: If no ``results.json`` is found.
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
    html = env.get_template(TEMPLATE_NAME).render(
        title=title,
        results_file=results_file,
        summary=[(status, getattr(results_file.summary, status)) for status in _STATUSES],
        total=len(results_file.results),
        identity=_identity(results_file),
        groups=_groups(root, results_file, output, default_group_name, render_artifacts),
        render_message=render_message,
        render_description=render_description,
        render_traceback=render_traceback,
        render_context=render_context,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")
    return output
