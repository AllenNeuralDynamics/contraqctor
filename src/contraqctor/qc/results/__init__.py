"""Self-describing QC results format: models, JSON Schema, constants, output inference, stream references, codecs and the writer."""

from ._codecs import (
    Codec,
    CodecRegistry,
    MatplotlibPngCodec,
    NumpyImagePngCodec,
    PilPngCodec,
    default_registry,
)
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
from ._writer import to_results_file, write_results

__all__ = [
    "ASSETS_FOLDER",
    "FORMAT_VERSION",
    "RESULTS_FILE",
    "RESULTS_FOLDER",
    "Artifact",
    "Codec",
    "CodecRegistry",
    "ContractRef",
    "ErrorInfo",
    "MatplotlibPngCodec",
    "MetricSpec",
    "NumpyImagePngCodec",
    "Outputs",
    "PilPngCodec",
    "ResultEntry",
    "ResultsFile",
    "StreamRef",
    "Summary",
    "default_registry",
    "infer_outputs",
    "json_schema",
    "primary_stream",
    "stream_ref",
    "to_results_file",
    "write_results",
]
