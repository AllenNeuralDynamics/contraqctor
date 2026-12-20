"""Self-describing QC results format: models, JSON Schema and constants."""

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
    "ResultEntry",
    "ResultsFile",
    "StreamRef",
    "Summary",
    "json_schema",
]
