"""Pydantic models of the QC results format and its JSON Schema.

A QC run is written as a results folder holding a ``results.json`` file (a
:class:`ResultsFile`) and an ``assets`` folder with the artifacts the results refer
to. ``RESULTS_FOLDER`` is the conventional name of a results folder kept inside a raw
data asset (``<asset>/contraqctor_qc``), the layout older versions always wrote.
"""

import datetime
from typing import Any, Literal

from pydantic import AwareDatetime, BaseModel, computed_field, field_validator

FORMAT_VERSION = 1
RESULTS_FOLDER = "contraqctor_qc"
RESULTS_FILE = "results.json"
ASSETS_FOLDER = "assets"

StatusLiteral = Literal["passed", "failed", "warning", "skipped", "error"]


class StreamRef(BaseModel):
    """Reference to the data stream a result checked.

    Attributes:
        path: Names from the dataset root down to the stream.
        instance: Keys of the dynamic collection instance the stream belongs to;
            empty when the stream is not inside a dynamic collection.
    """

    path: list[str]
    instance: list[str] = []


class MetricSpec(BaseModel):
    """Description of a metric: its unit and the range it is expected in.

    Attributes:
        unit: Unit of the metric, if any.
        min: Lowest expected value, if any.
        max: Highest expected value, if any.
    """

    unit: str | None = None
    min: float | None = None
    max: float | None = None


class Artifact(BaseModel):
    """A file a result produced, stored in the results folder.

    Attributes:
        name: Name of the artifact within its result.
        codec: Name of the codec that encoded the artifact.
        media_type: Media type of the stored file (e.g. ``image/png``).
        path: Location of the file relative to the results folder, ``/``-separated.
    """

    name: str
    codec: str
    media_type: str
    path: str


class ErrorInfo(BaseModel):
    """Details of an exception raised while running a test.

    Attributes:
        type: Name of the exception type.
        message: Exception message.
        traceback: Formatted traceback, if available.
    """

    type: str
    message: str
    traceback: str | None = None


class ResultEntry(BaseModel):
    """The outcome of a single test.

    Attributes:
        group: Group the suite ran in, or ``None`` when ungrouped.
        suite: Qualified class path of the test suite.
        test: Name of the test method.
        stream: Stream the test checked, if known.
        status: Outcome of the test.
        message: Message the test reported.
        description: Description of the test.
        metrics: Scalar values the test measured, by name.
        metric_specs: Units and expected ranges of the metrics, by metric name.
        tables: Tabular values the test produced, as lists of records, by name.
        artifacts: Files the test produced.
        data: Any other JSON value the test returned.
        error: Details of the exception, when the test errored.
    """

    group: str | None
    suite: str
    test: str
    stream: StreamRef | None
    status: StatusLiteral
    message: str | None
    description: str | None
    metrics: dict[str, float | int | bool | None] = {}
    metric_specs: dict[str, MetricSpec] = {}
    tables: dict[str, list[dict[str, Any]]] = {}
    artifacts: list[Artifact] = []
    data: Any = None
    error: ErrorInfo | None = None

    @computed_field(
        description="Key identifying the result across sessions: '{suite short name}.{test} @ {location}'. "
        "Computed from the other fields; ignored on input."
    )
    @property
    def key(self) -> str:
        """Key identifying the result across sessions.

        The key is written to ``results.json``; a ``key`` found in the input is ignored
        and recomputed from the other fields.

        The key is ``"{suite short name}.{test} @ {location}"``, where the
        location is the stream path joined by ``.`` (with ``[*]`` appended for
        instances of a dynamic collection), or the group (``"ungrouped"`` when
        ``None``) if there is no stream.

        Returns:
            str: The result key.
        """
        suite_name = self.suite.rsplit(".", 1)[-1]
        if self.stream is not None:
            location = ".".join(self.stream.path)
            if self.stream.instance:
                location += "[*]"
        else:
            location = self.group if self.group is not None else "ungrouped"
        return f"{suite_name}.{self.test} @ {location}"


class ContractRef(BaseModel):
    """Reference to the data contract the results were computed on.

    Attributes:
        name: Name of the contract.
        version: Version of the contract, if known.
    """

    name: str
    version: str | None


class Summary(BaseModel):
    """Number of results with each status.

    Attributes:
        passed: Number of passed results.
        failed: Number of failed results.
        warning: Number of results with a warning.
        skipped: Number of skipped results.
        error: Number of errored results.
    """

    passed: int = 0
    failed: int = 0
    warning: int = 0
    skipped: int = 0
    error: int = 0


class ResultsFile(BaseModel):
    """Contents of a ``results.json`` file.

    Attributes:
        format_version: Version of the results format.
        created: When the results were written; timezone-aware, stored in UTC.
        contraqctor_version: Version of contraqctor that wrote the results.
        contract: Data contract the results were computed on, if any.
        session: Session metadata (base ``Session`` fields), if available.
        rig: Rig metadata (base ``Rig`` fields), if available.
        summary: Number of results with each status.
        results: The test results.
    """

    format_version: Literal[1] = FORMAT_VERSION
    created: AwareDatetime
    contraqctor_version: str
    contract: ContractRef | None
    session: dict[str, Any] | None
    rig: dict[str, Any] | None
    summary: Summary
    results: list[ResultEntry]

    @field_validator("created")
    @classmethod
    def _to_utc(cls, value: datetime.datetime) -> datetime.datetime:
        """Convert the creation datetime to UTC.

        Args:
            value: A timezone-aware datetime.

        Returns:
            datetime.datetime: The same instant in UTC.
        """
        return value.astimezone(datetime.timezone.utc)


def json_schema() -> dict[str, Any]:
    """Return the JSON Schema of a ``results.json`` file.

    The schema is generated in serialization mode, so it describes the file as written,
    including each result's computed ``key``.

    Returns:
        dict[str, Any]: The JSON Schema of :class:`ResultsFile`.
    """
    return ResultsFile.model_json_schema(mode="serialization")
