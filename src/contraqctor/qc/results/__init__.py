"""Self-describing QC results format: models, JSON Schema, constants and output inference."""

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
]
