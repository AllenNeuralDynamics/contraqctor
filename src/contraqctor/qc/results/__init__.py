"""Self-describing QC results format: models, JSON Schema, constants, output inference, stream references, codecs, the writer, the reader, the HTML report and the Parquet cache."""

from ._cache import (
    CACHE_FORMAT_VERSION,
    append_to_cache,
    build_cache,
    cache_rows,
    compact_cache,
    read_manifest,
)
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
from ._reader import artifact_bytes, load_artifact, read_results
from ._report import render_report
from ._stream import primary_stream, stream_ref
from ._writer import to_results_file, write_results

__all__ = [
    "ASSETS_FOLDER",
    "CACHE_FORMAT_VERSION",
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
    "append_to_cache",
    "artifact_bytes",
    "build_cache",
    "cache_rows",
    "compact_cache",
    "default_registry",
    "infer_outputs",
    "json_schema",
    "load_artifact",
    "primary_stream",
    "read_manifest",
    "read_results",
    "render_report",
    "stream_ref",
    "to_results_file",
    "write_results",
]
