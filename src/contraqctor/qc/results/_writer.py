"""Write QC results as a results folder: ``results.json`` and an ``assets`` folder.

Paths may be ``str``, ``os.PathLike`` or any pathlib-like object (for example an
fsspec-backed ``UPath``); only ``/``, ``mkdir``, ``write_text``, ``exists``, ``is_dir``,
``iterdir``, ``unlink`` and ``rmdir`` are used on them.
"""

import datetime
import importlib.metadata
import logging
import os
import re
import typing as t
from collections.abc import Mapping, Sequence
from pathlib import Path

import pydantic

from ._codecs import CodecRegistry, default_registry
from ._infer import infer_outputs
from ._model import (
    ASSETS_FOLDER,
    RESULTS_FILE,
    Artifact,
    ContractRef,
    ErrorInfo,
    ResultEntry,
    ResultsFile,
    Summary,
)
from ._stream import stream_ref

if t.TYPE_CHECKING:
    from ...contract.collection import Dataset
    from ..base import Result

__all__ = ["to_results_file", "write_results"]

logger = logging.getLogger("contraqctor.qc")

ResultsInput = t.Union[Mapping[t.Optional[str], Sequence["Result"]], Sequence["Result"]]
TPath = t.TypeVar("TPath")

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]")


def _grouped(results: ResultsInput) -> list[tuple[t.Optional[str], "Result"]]:
    """Pair each result with its group; a flat sequence is the group ``None``.

    Args:
        results: Results by group, as returned by ``Runner.run_all``, or a flat sequence.

    Returns:
        The ``(group, result)`` pairs in order.
    """
    if isinstance(results, Mapping):
        return [(group, result) for group, items in results.items() for result in items]
    return [(None, result) for result in results]


def _contraqctor_version() -> str:
    """Return the installed contraqctor version, or ``"unknown"``."""
    try:
        return importlib.metadata.version("contraqctor")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _base_dump(raw: t.Any, model: type[pydantic.BaseModel]) -> t.Optional[dict[str, t.Any]]:
    """Dump raw metadata as its base model, keeping the base fields present if it does not validate.

    Args:
        raw: The raw parsed metadata file.
        model: The base model (``Session`` or ``Rig``).

    Returns:
        The JSON dump of the base model, the base fields found in ``raw``, or None if
        ``raw`` is not a dictionary.
    """
    if not isinstance(raw, dict):
        return None
    try:
        return model.model_validate(raw).model_dump(mode="json")
    except pydantic.ValidationError:
        return {key: raw[key] for key in model.model_fields if key in raw}


def _metadata(dataset: t.Optional["Dataset"], role: str) -> t.Optional[dict[str, t.Any]]:
    """Return the base dump of the session or rig metadata of a dataset.

    Args:
        dataset: The dataset, if any.
        role: ``"session"`` or ``"rig"``.

    Returns:
        The base model dump, or None when there is no dataset, metadata or readable file.
    """
    if dataset is None:
        return None
    try:
        metadata = getattr(dataset, "metadata", None)
        file = getattr(metadata, role, None) if metadata is not None else None
        if file is None:
            return None
        raw = file.json
    except Exception as error:  # a missing or unreadable metadata file means no metadata
        logger.debug("Could not read %s metadata: %s", role, error)
        return None
    if role == "session":
        from aind_behavior_services.session import Session

        return _base_dump(raw, Session)
    from aind_behavior_services.rig import Rig

    return _base_dump(raw, Rig)


def _suite_path(result: "Result") -> str:
    """Return the qualified class path of the suite of a result, or its suite name."""
    suite = result.suite_reference
    if suite is None:
        return result.suite_name
    return f"{type(suite).__module__}.{type(suite).__qualname__}"


def _error(result: "Result") -> t.Optional[ErrorInfo]:
    """Return the error details of an errored result, or None for any other status."""
    from ..base import Status

    if result.status != Status.ERROR:
        return None
    exception = result.exception
    if exception is None:
        return ErrorInfo(type="Error", message=result.message or "", traceback=result.traceback)
    return ErrorInfo(type=type(exception).__name__, message=str(exception), traceback=result.traceback)


class _AssetWriter:
    """Encodes exportables into an assets folder under unique, sanitized file names."""

    def __init__(self, assets_dir: t.Any, registry: CodecRegistry) -> None:
        """Create a writer.

        Args:
            assets_dir: The existing assets folder.
            registry: Codecs used to encode the exportables.
        """
        self._dir = assets_dir
        self._registry = registry
        self._used: set[str] = set()

    def _file_name(self, group: t.Optional[str], test: str, name: str, extension: str) -> str:
        """Return a sanitized file name not used before in this folder.

        Args:
            group: Group of the result, or None.
            test: Test name.
            name: Artifact name.
            extension: File extension, including the dot.

        Returns:
            The file name.
        """
        stem = _UNSAFE.sub("_", f"{group or 'ungrouped'}.{test}.{name}")
        extension = _UNSAFE.sub("_", extension)
        candidate, n = f"{stem}{extension}", 1
        while candidate.lower() in self._used:
            n += 1
            candidate = f"{stem}-{n}{extension}"
        self._used.add(candidate.lower())
        return candidate

    def write(self, group: t.Optional[str], test: str, name: str, obj: t.Any) -> t.Optional[Artifact]:
        """Encode one exportable; on failure log a warning and return None.

        Args:
            group: Group of the result, or None.
            test: Test name.
            name: Artifact name.
            obj: The object to encode.

        Returns:
            The artifact, or None if it was skipped.
        """
        try:
            codec = self._registry.find(obj)
        except Exception as error:
            logger.warning("Looking up a codec for artifact %r of %s failed: %s; skipping it.", name, test, error)
            return None
        if codec is None:
            logger.warning("No codec for artifact %r of %s (%s); skipping it.", name, test, type(obj).__name__)
            return None
        file_name = self._file_name(group, test, name, codec.extension)
        path = self._dir / file_name
        try:
            codec.encode(obj, path)
        except Exception as error:
            logger.warning(
                "Codec %s failed to encode artifact %r of %s: %s; skipping it.", codec.name, name, test, error
            )
            try:
                if path.exists():
                    path.unlink()
            except OSError:
                pass
            return None
        return Artifact(name=name, codec=codec.name, media_type=codec.media_type, path=f"{ASSETS_FOLDER}/{file_name}")


def _entry(group: t.Optional[str], result: "Result", assets: t.Optional[_AssetWriter]) -> ResultEntry:
    """Convert a result to a results-file entry, writing its artifacts when ``assets`` is given.

    Args:
        group: Group of the result, or None.
        result: The result.
        assets: Writer of the artifacts, or None to write none.

    Returns:
        The entry.
    """
    outputs = infer_outputs(result)
    artifacts: list[Artifact] = []
    if assets is not None:
        for name, exportable in outputs.exportables.items():
            artifact = assets.write(group, result.test_name, name, exportable.asset)
            if artifact is not None:
                artifacts.append(artifact)
    suite = result.suite_reference
    return ResultEntry(
        group=group,
        suite=_suite_path(result),
        test=result.test_name,
        stream=stream_ref(suite) if suite is not None else None,
        status=str(result.status),
        message=result.message,
        description=result.description,
        metrics=outputs.metrics,
        metric_specs=outputs.metric_specs,
        tables=outputs.tables,
        artifacts=artifacts,
        data=outputs.data,
        error=_error(result),
    )


def to_results_file(
    results: ResultsInput,
    *,
    dataset: t.Optional["Dataset"] = None,
    registry: t.Optional[CodecRegistry] = None,
    assets_dir: t.Any = None,
) -> ResultsFile:
    """Build the contents of a ``results.json`` file from QC results.

    Args:
        results: Results by group, as returned by ``Runner.run_all``, or a flat sequence
            (group ``None``).
        dataset: The dataset the results were computed on; gives the contract, session and rig.
        registry: Codecs used to encode artifacts. Defaults to :func:`default_registry`.
        assets_dir: Existing folder to write artifacts to, the ``assets`` folder of a
            results folder. None writes no artifacts.

    Returns:
        ResultsFile: The results file.
    """
    assets = None
    if assets_dir is not None:
        assets = _AssetWriter(assets_dir, registry if registry is not None else default_registry())
    entries = [_entry(group, result, assets) for group, result in _grouped(results)]
    summary = Summary()
    for entry in entries:
        setattr(summary, entry.status, getattr(summary, entry.status) + 1)
    contract = None
    if dataset is not None:
        contract = ContractRef(name=type(dataset).__name__, version=getattr(dataset, "version", None))
    return ResultsFile(
        created=datetime.datetime.now(datetime.timezone.utc),
        contraqctor_version=_contraqctor_version(),
        contract=contract,
        session=_metadata(dataset, "session"),
        rig=_metadata(dataset, "rig"),
        summary=summary,
        results=entries,
    )


def _as_path(folder: t.Any) -> t.Any:
    """Return ``folder`` as a path.

    A URL string (one containing ``://``, such as ``s3://bucket/session``) becomes a
    ``upath.UPath``; any other ``str`` or plain ``os.PathLike`` becomes ``pathlib.Path``.

    Args:
        folder: A string, ``os.PathLike`` or pathlib-like object.

    Returns:
        The path; pathlib-like objects are returned untouched.

    Raises:
        ValueError: If ``folder`` is a URL string and ``universal-pathlib`` is not installed.
    """
    if isinstance(folder, str):
        if "://" in folder:
            try:
                from upath import UPath
            except ImportError as error:
                raise ValueError(
                    f"{folder!r} is a URL; install `universal-pathlib` to use it, "
                    "or pass a path object (for example a `UPath`) instead of a string."
                ) from error
            return UPath(folder)
        return Path(folder)
    if hasattr(folder, "mkdir") and hasattr(folder, "__truediv__"):
        return folder
    return Path(os.fspath(folder))


def _remove_tree(path: t.Any) -> None:
    """Delete a folder and everything in it, or a file, using only the pathlib API.

    Removing an emptied folder may fail without harm: object stores have no empty
    prefixes, so ``FileNotFoundError`` and ``NotADirectoryError`` are ignored. A
    ``PermissionError`` (a folder held open on Windows, or object-store credentials
    that may write but not delete) is logged once as a warning and the rest is left in
    place: the files written next replace those with the same name, and
    ``results.json`` lists only the new ones.

    Args:
        path: The folder (or file) to delete.
    """
    try:
        _delete_tree(path)
    except PermissionError as error:
        logger.warning("Could not delete %s: %s; leaving the old files in place.", path, error)


def _delete_tree(path: t.Any) -> None:
    """Delete a folder and everything in it, or a file; a ``PermissionError`` propagates."""
    if not path.is_dir():
        path.unlink()
        return
    for child in path.iterdir():
        _delete_tree(child)
    try:
        path.rmdir()
    except (FileNotFoundError, NotADirectoryError):
        pass


@t.overload
def write_results(
    results: ResultsInput,
    folder: str,
    *,
    dataset: t.Optional["Dataset"] = None,
    registry: t.Optional[CodecRegistry] = None,
) -> Path:
    """A ``str`` folder gives a ``pathlib.Path``."""


@t.overload
def write_results(
    results: ResultsInput,
    folder: TPath,
    *,
    dataset: t.Optional["Dataset"] = None,
    registry: t.Optional[CodecRegistry] = None,
) -> TPath:
    """A path-like folder gives the same type (a plain ``os.PathLike`` gives a ``pathlib.Path``)."""


def write_results(
    results: ResultsInput,
    folder: t.Any,
    *,
    dataset: t.Optional["Dataset"] = None,
    registry: t.Optional[CodecRegistry] = None,
) -> t.Any:
    """Write QC results into ``folder``.

    Writes ``folder/results.json`` and the artifacts in ``folder/assets/``, creating
    ``folder`` if needed; an existing ``assets`` folder is deleted first. The caller picks
    the folder, for example ``<output>/<asset>`` for a QC runner, or
    ``<asset>/contraqctor_qc`` to keep the results inside a raw data asset.

    Args:
        results: Results by group, as returned by ``Runner.run_all``, or a flat sequence
            (group ``None``).
        folder: The results folder: a ``str``, ``os.PathLike`` or pathlib-like object
            (for example a ``UPath``).
        dataset: The dataset the results were computed on; gives the contract, session and rig.
        registry: Codecs used to encode artifacts. Defaults to :func:`default_registry`.

    Returns:
        The results folder: a ``pathlib.Path`` for a ``str`` or ``os.PathLike``
        input, otherwise the same type as ``folder``.
    """
    root = _as_path(folder)
    root.mkdir(parents=True, exist_ok=True)
    assets_dir = root / ASSETS_FOLDER
    if assets_dir.exists():
        _remove_tree(assets_dir)
    assets_dir.mkdir(parents=True, exist_ok=True)
    results_file = to_results_file(results, dataset=dataset, registry=registry, assets_dir=assets_dir)
    (root / RESULTS_FILE).write_text(results_file.model_dump_json(indent=2), encoding="utf-8")
    return root
