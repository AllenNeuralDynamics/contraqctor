"""Read QC results from a results folder written by :func:`write_results`.

A results folder is any folder holding ``results.json`` and ``assets/``. Folders written
by older versions, which nested it as ``<folder>/contraqctor_qc``, are still read: every
function here also accepts the parent of a ``contraqctor_qc`` results folder.

Paths may be ``str``, ``os.PathLike`` or any pathlib-like object (for example an
fsspec-backed ``UPath``); only ``/``, ``exists``, ``read_text`` and ``read_bytes`` are
used on them.
"""

import json
import typing as t
from pathlib import PurePosixPath, PureWindowsPath

from ._codecs import CodecRegistry, default_registry
from ._model import FORMAT_VERSION, RESULTS_FILE, RESULTS_FOLDER, Artifact, ResultsFile
from ._writer import _as_path

__all__ = ["artifact_bytes", "load_artifact", "read_results"]


def _results_root(folder: t.Any) -> t.Any:
    """Return the results folder given that folder or the parent of a ``contraqctor_qc`` one.

    Args:
        folder: The results folder, or a folder holding ``contraqctor_qc/results.json``.

    Returns:
        The folder holding ``results.json``.

    Raises:
        FileNotFoundError: If neither ``folder`` nor ``folder/contraqctor_qc`` holds a
            ``results.json``.
    """
    path = _as_path(folder)
    if (path / RESULTS_FILE).exists():
        return path
    nested = path / RESULTS_FOLDER
    if (nested / RESULTS_FILE).exists():
        return nested
    raise FileNotFoundError(f"No {RESULTS_FILE} in {path} or in {nested}.")


def _artifact_path(root: t.Any, artifact: Artifact) -> t.Any:
    """Return the location of an artifact file, refusing paths that leave the results folder.

    Args:
        root: The results folder.
        artifact: The artifact.

    Returns:
        The artifact file path.

    Raises:
        ValueError: If the artifact path is empty, absolute or contains ``..``.
    """
    relative = artifact.path
    parts = PurePosixPath(relative.replace("\\", "/")).parts
    if (
        not parts
        or PurePosixPath(relative).is_absolute()
        or PureWindowsPath(relative).anchor
        or relative.startswith(("/", "\\"))
        or ".." in parts
    ):
        raise ValueError(f"Artifact path {relative!r} escapes the results folder.")
    path = root
    for part in parts:
        path = path / part
    return path


def read_results(folder: t.Any) -> ResultsFile:
    """Read the ``results.json`` of a results folder.

    Args:
        folder: The results folder, or a folder holding ``contraqctor_qc/results.json``:
            a ``str``, ``os.PathLike`` or pathlib-like object (for example a ``UPath``).

    Returns:
        ResultsFile: The validated results file.

    Raises:
        FileNotFoundError: If no ``results.json`` is found.
        ValueError: If the file has a ``format_version`` this reader does not support.
    """
    root = _results_root(folder)
    raw = json.loads((root / RESULTS_FILE).read_text(encoding="utf-8"))
    version = raw.get("format_version") if isinstance(raw, dict) else None
    if version != FORMAT_VERSION:
        raise ValueError(
            f"Unsupported QC results format_version {version!r} in {root / RESULTS_FILE}; "
            f"this version of contraqctor reads format_version {FORMAT_VERSION}."
        )
    return ResultsFile.model_validate(raw)


def artifact_bytes(folder: t.Any, artifact: Artifact) -> bytes:
    """Return the raw bytes of an artifact file.

    Args:
        folder: The results folder, or a folder holding ``contraqctor_qc/results.json``.
        artifact: The artifact, from a :class:`ResultsFile` read from that folder.

    Returns:
        bytes: Contents of the artifact file.

    Raises:
        FileNotFoundError: If no ``results.json`` is found.
        ValueError: If the artifact path escapes the results folder.
    """
    return _artifact_path(_results_root(folder), artifact).read_bytes()


def load_artifact(folder: t.Any, artifact: Artifact, registry: t.Optional[CodecRegistry] = None) -> t.Any:
    """Decode an artifact with the codec it was written with.

    Args:
        folder: The results folder, or a folder holding ``contraqctor_qc/results.json``.
        artifact: The artifact, from a :class:`ResultsFile` read from that folder.
        registry: Codecs to decode with. Defaults to :func:`default_registry`.

    Returns:
        The decoded object (a ``PIL.Image.Image`` for the PNG codecs).

    Raises:
        FileNotFoundError: If no ``results.json`` is found.
        ValueError: If the artifact path escapes the results folder.
        KeyError: If no codec in the registry has the artifact's codec name.
    """
    path = _artifact_path(_results_root(folder), artifact)
    codec = (registry if registry is not None else default_registry()).get(artifact.codec)
    return codec.decode(path)
