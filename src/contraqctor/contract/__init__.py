"""Statically typed, class-declared data contracts."""

from . import camera, csv, harp, json, metadata, mux, render, text, utils, versions
from .base import (
    AbsentStreamError,
    AmbiguousPathError,
    DataStream,
    Paths,
    Reader,
    StreamPath,
    implicit_loading,
    local_file,
    optional,
    resolve_path,
)
from .collection import Collection, Dataset, DynamicCollection, alias, deprecated_alias
from .metadata import BaseMetadata, JsonMetadata, Metadata, MetadataFile
from .render import print_contract
from .utils import describe_contract
from .versions import ContractVersions, UnsupportedVersionError, VersionRange

__all__ = [
    "DataStream",
    "Reader",
    "Collection",
    "DynamicCollection",
    "Dataset",
    "BaseMetadata",
    "JsonMetadata",
    "Metadata",
    "MetadataFile",
    "ContractVersions",
    "UnsupportedVersionError",
    "VersionRange",
    "optional",
    "alias",
    "deprecated_alias",
    "Paths",
    "StreamPath",
    "AbsentStreamError",
    "AmbiguousPathError",
    "resolve_path",
    "implicit_loading",
    "local_file",
    "describe_contract",
    "print_contract",
    "camera",
    "csv",
    "harp",
    "json",
    "metadata",
    "mux",
    "render",
    "text",
    "utils",
    "versions",
]
