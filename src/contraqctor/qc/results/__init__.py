"""Self-describing QC results format: models, JSON Schema, constants, output inference and stream references."""

from ._infer import Outputs, infer_outputs
from ._model import (
    ASSETS_FOLDER,
    FORMAT_VERSION,
    RESULTS_FILE,
    RESULTS_FOLDER,
    Artifact,
    ContractRef,
    ErrorInfo,
    MetricSpec,
    ResultEntry,
    ResultsFile,
    StreamRef,
    Summary,
    json_schema,
)
from ._stream import primary_stream, stream_ref

__all__ = [
    "ASSETS_FOLDER",
    "FORMAT_VERSION",
    "RESULTS_FILE",
    "RESULTS_FOLDER",
    "Artifact",
    "ContractRef",
    "ErrorInfo",
    "MetricSpec",
    "Outputs",
    "ResultEntry",
    "ResultsFile",
    "StreamRef",
    "Summary",
    "infer_outputs",
    "json_schema",
    "primary_stream",
    "stream_ref",
]
