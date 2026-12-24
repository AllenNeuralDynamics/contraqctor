"""Export QC results to an AIND ``quality_control.json`` file.

The models below are minimal copies of the ``QCStatus``, ``QCMetric`` and
``QualityControl`` models of aind-data-schema 2.9.2 (schema version 2.4.2), so
the export does not depend on aind-data-schema. Only the field names, literals
and defaults are copied; aind-data-schema's validators are not.
"""

import json
import os
import posixpath
from typing import Any, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict

from ..results import ResultEntry, ResultsFile

SCHEMA_VERSION = "2.4.2"
DESCRIBED_BY = (
    "https://raw.githubusercontent.com/AllenNeuralDynamics/aind-data-schema/main/src/"
    "aind_data_schema/core/quality_control.py"
)
STAGE = "Raw data"

ALLOW_FAILURE_TAG = ("qc_policy", "allow_failure")
"""Tag ``(key, value)`` added to every metric by ``allow_failures=True``, and listed in ``allow_tag_failures``."""

StatusLiteral = Literal["Pass", "Fail", "Pending"]


class QCStatus(BaseModel):
    """Status of a metric, set by an evaluator.

    Attributes:
        object_type: Type tag of the object.
        evaluator: Who set the status.
        status: The status.
        timestamp: When the status was set.
    """

    model_config = ConfigDict(extra="forbid")

    object_type: Literal["QC status"] = "QC status"
    evaluator: str
    status: StatusLiteral
    timestamp: AwareDatetime


class QCMetric(BaseModel):
    """A single quality control metric.

    Attributes:
        object_type: Type tag of the object.
        name: Name of the metric.
        modality: AIND modality object, as a dict (e.g. ``{"name": "Behavior", "abbreviation": "behavior"}``).
        stage: When during processing the metric was computed.
        value: Value of the metric.
        status_history: Statuses of the metric, oldest first.
        description: Description of the value and of the rule linking it to the status.
        reference: Reference image URL or plot type.
        tags: Tags used to group metrics.
        evaluated_assets: Other data assets the metric depends on; ``None`` for single-asset metrics.
    """

    model_config = ConfigDict(extra="forbid")

    object_type: Literal["QC metric"] = "QC metric"
    name: str
    modality: dict[str, str]
    stage: Literal["Raw data", "Processing", "Analysis", "Multi-asset"]
    value: Any
    status_history: list[QCStatus]
    description: str | None = None
    reference: str | None = None
    tags: dict[str, str] = {}
    evaluated_assets: list[str] | None = None


class QualityControl(BaseModel):
    """Quality control metrics evaluated on a data asset.

    Attributes:
        object_type: Type tag of the object.
        describedBy: URL of the aind-data-schema source describing the model.
        schema_version: Version of the quality control schema.
        metrics: The metrics.
        key_experimenters: Experimenters responsible for the quality control.
        notes: Free-form notes.
        default_grouping: Tag keys used to group metrics for visualization.
        allow_tag_failures: Tag values allowed to fail without failing the overall QC.
        status: Status per tag, modality and stage; computed by aind-data-schema, left ``None`` here.
    """

    model_config = ConfigDict(extra="forbid")

    object_type: Literal["Quality control"] = "Quality control"
    describedBy: Literal[DESCRIBED_BY] = DESCRIBED_BY
    schema_version: Literal["2.4.2"] = SCHEMA_VERSION
    metrics: list[QCMetric]
    key_experimenters: list[str] | None = None
    notes: str | None = None
    default_grouping: list[str | tuple[str, ...]]
    allow_tag_failures: list[str] = []
    status: dict | None = None


_STATUS: dict[str, StatusLiteral] = {"passed": "Pass", "warning": "Pass", "failed": "Fail", "error": "Fail"}


def _metric_name(entry: ResultEntry) -> str:
    """Return the metric name of a result.

    The name is the result key; for an instance of a dynamic collection, the
    trailing ``[*]`` is replaced by the instance names joined by ``/``, so the
    name is unique per instance.

    Args:
        entry: The result.

    Returns:
        str: The metric name.
    """
    key = entry.key
    if entry.stream is not None and entry.stream.instance and key.endswith("[*]"):
        key = f"{key[:-3]}[{'/'.join(entry.stream.instance)}]"
    return key


def _metric(
    entry: ResultEntry,
    *,
    modality: dict[str, str],
    evaluator: str,
    results: ResultsFile,
    reference_prefix: str | None,
    allow_failures: bool,
) -> QCMetric:
    """Convert a result to a metric.

    Args:
        entry: The result; must not be skipped.
        modality: AIND modality object, as a dict.
        evaluator: Name recorded as the evaluator of the status.
        results: The results file the entry belongs to.
        reference_prefix: ``/``-separated path prepended to the artifact path, or ``None``.
        allow_failures: Whether to add the ``ALLOW_FAILURE_TAG``.

    Returns:
        QCMetric: The metric.
    """
    tags = {
        "group": entry.group if entry.group is not None else "ungrouped",
        "suite": entry.suite,
    }
    if entry.status == "warning":
        tags["contraqctor_status"] = "warning"
    if allow_failures:
        tags[ALLOW_FAILURE_TAG[0]] = ALLOW_FAILURE_TAG[1]
    reference = entry.artifacts[0].path if entry.artifacts else None
    if reference is not None and reference_prefix:
        reference = posixpath.normpath(posixpath.join(reference_prefix, reference))
    return QCMetric(
        name=_metric_name(entry),
        modality=modality,
        stage=STAGE,
        value=dict(entry.metrics) if entry.metrics else {"status": entry.status},
        status_history=[QCStatus(evaluator=evaluator, status=_STATUS[entry.status], timestamp=results.created)],
        description=entry.description,
        reference=reference,
        tags=tags,
    )


def to_quality_control(
    results: ResultsFile,
    *,
    modality: dict[str, str],
    evaluator: str = "contraqctor",
    reference_prefix: str | None = None,
    allow_failures: bool = False,
) -> dict[str, Any]:
    """Convert QC results to an AIND ``quality_control.json`` document.

    Each result that was not skipped becomes one metric. Passed results and
    warnings get the ``Pass`` status (warnings are also tagged
    ``contraqctor_status: warning``); failed and errored results get ``Fail``.
    Metrics are tagged with their ``group`` and ``suite`` and grouped by ``group``.

    A metric's ``reference`` is its first artifact's path. Artifact paths are relative to
    the results folder, while AIND resolves references relative to ``quality_control.json``;
    pass ``reference_prefix`` (the results folder as seen from the document) to bridge the two.
    ``write_quality_control`` computes it for you.

    Args:
        results: The QC results.
        modality: AIND modality object as a dict, e.g.
            ``Modality.BEHAVIOR.model_dump(mode="json")`` from ``aind_data_schema_models``.
        evaluator: Name recorded as the evaluator of every status.
        reference_prefix: ``/``-separated path prepended to each artifact path in ``reference``.
            ``None`` keeps the paths relative to the results folder.
        allow_failures: Tag every metric with ``ALLOW_FAILURE_TAG`` and list it in
            ``allow_tag_failures``, so failing metrics are reported without failing the overall QC.

    Returns:
        dict[str, Any]: The JSON-compatible ``QualityControl`` document.

    Examples:
        ```python
        from contraqctor.qc.export import to_quality_control
        from contraqctor.qc.results import read_results

        qc = to_quality_control(
            read_results("path/to/results"),
            modality={"name": "Behavior", "abbreviation": "behavior"},
        )
        ```
    """
    metrics = [
        _metric(
            entry,
            modality=modality,
            evaluator=evaluator,
            results=results,
            reference_prefix=reference_prefix,
            allow_failures=allow_failures,
        )
        for entry in results.results
        if entry.status != "skipped"
    ]
    allow_tag_failures = [":".join(ALLOW_FAILURE_TAG)] if allow_failures else []
    return QualityControl(
        metrics=metrics, default_grouping=["group"], allow_tag_failures=allow_tag_failures
    ).model_dump(mode="json")


def write_quality_control(
    results: ResultsFile,
    path: str | os.PathLike,
    *,
    modality: dict[str, str],
    evaluator: str = "contraqctor",
    results_folder: str | os.PathLike | None = None,
    allow_failures: bool = False,
) -> None:
    """Write QC results as an AIND ``quality_control.json`` file.

    Parent folders of ``path`` are created if needed. Artifacts are not copied: with
    ``results_folder``, each ``reference`` points at the artifact inside the results folder,
    relative to ``path``.

    Args:
        results: The QC results.
        path: Path of the file to write.
        modality: AIND modality object, as a dict.
        evaluator: Name recorded as the evaluator of every status.
        results_folder: The folder ``results`` was read from. ``None`` keeps the references
            relative to the results folder (correct only when ``path`` is inside it).
        allow_failures: See ``to_quality_control``.

    Examples:
        ```python
        write_quality_control(
            read_results("out/raw_qc"),
            "out/quality_control.json",
            modality={"name": "Behavior", "abbreviation": "behavior"},
            results_folder="out/raw_qc",
            allow_failures=True,
        )
        # references read "raw_qc/assets/<file>.png"
        ```
    """
    reference_prefix = None
    if results_folder is not None:
        document_folder = os.path.dirname(os.path.abspath(os.fspath(path)))
        relative = os.path.relpath(os.path.abspath(os.fspath(results_folder)), document_folder)
        reference_prefix = relative.replace(os.sep, "/")
    document = to_quality_control(
        results,
        modality=modality,
        evaluator=evaluator,
        reference_prefix=reference_prefix,
        allow_failures=allow_failures,
    )
    os.makedirs(os.path.dirname(os.fspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(document, f, indent=2)
