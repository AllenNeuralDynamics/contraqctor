"""``ContractVersions``: pick the contract class of a dataset from its version.

A pipeline usually has one ``Dataset`` class per data format version. ``ContractVersions``
holds them by version range, reads the version of a session and opens it with the matching
class, so each pipeline does not reimplement "read the version, pick the class by range".
"""

import json
import os
import re
from typing import Any, Callable, Generic

from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import Version
from typing_extensions import TypeVar

from .base import StreamPath, _as_path
from .collection import Dataset
from .metadata import Metadata

__all__ = ["ContractVersions", "UnsupportedVersionError", "VersionSource", "release_version"]

TDataset = TypeVar("TDataset", bound=Dataset, default=Dataset)
"""Type variable for the dataset classes a ``ContractVersions`` holds."""

VersionSource = Callable[[StreamPath], str | None]
"""Reads the version of the dataset at a root folder; None when it cannot be found."""

_RELEASE = re.compile(r"^\s*[vV]?(\d+(?:\.\d+)*)")
_VERSION_KEYS = ("version", "schema_version")
_VERSION_FILES = ("task", "session")


class UnsupportedVersionError(ValueError):
    """Raised when no registered contract matches a version, or no version is available."""


def release_version(version: str) -> Version:
    """Parse the release part of a version, ignoring pre-release and build suffixes.

    Args:
        version: A version string such as ``"0.6.4"``, ``"1.0.0-rc.1"`` or ``"v1.2+build.5"``.

    Returns:
        The release as a ``packaging`` version (``1.0.0`` for ``"1.0.0-rc.1"``).

    Raises:
        UnsupportedVersionError: If the string does not start with a numeric release.
    """
    match = _RELEASE.match(version)
    if match is None:
        raise UnsupportedVersionError(f"'{version}' is not a version.")
    return Version(match.group(1))


def _metadata_version(dataset: type[Dataset], root: StreamPath) -> str | None:
    """Read the version from the task, else the session, file of a dataset class's ``Metadata``.

    The files are read as raw JSON, through the paths the class declares; ``version`` is used,
    else ``schema_version`` (older task files).

    Args:
        dataset: A dataset class.
        root: The root folder of the session.

    Returns:
        The version, or None when the class declares no ``Metadata`` or no file has one.
    """
    attr = next((a for a, child in dataset._declared.items() if isinstance(child, Metadata)), None)
    if attr is None:
        return None
    metadata: Metadata[Any, Any, Any] = getattr(dataset(root), attr)
    for role in _VERSION_FILES:
        stream = metadata[role]
        try:
            if not stream.exists():
                continue
            with stream.resolved_path.open("r", encoding="utf-8") as file:
                content = json.load(file)
        except (OSError, ValueError):
            continue
        if isinstance(content, dict):
            for key in _VERSION_KEYS:
                value = content.get(key)
                if isinstance(value, str) and value:
                    return value
    return None


class ContractVersions(Generic[TDataset]):
    """Dataset classes by version range, and the logic to open a session with the right one.

    Ranges are ``packaging`` specifiers (``">=0.4,<0.5"``), tried in registration order; the
    first that contains the version wins. Pre-release and build suffixes are ignored when
    matching (``"1.0.0-rc.1"`` matches ``">=1.0.0"``).

    The version of a session is read by ``version_from``. The default reads the ``Metadata``
    declared by the registered classes (and ``default``): the task file's ``version`` (or
    ``schema_version``), else the session file's, from the files each class declares.

    Args:
        version_from: Reads the version of the dataset at a root folder; None to use the
            ``Metadata`` of the registered classes.
        default: The class used when no version can be found; None to raise instead.

    Examples:
        ```python
        versions = ContractVersions[V04Dataset | V1Dataset]()
        versions.register(">=0.4,<0.5", V04Dataset)
        versions.register(">=1.0.0", V1Dataset)

        versions.resolve("1.0.0-rc.2")   # V1Dataset
        ds = versions.open("path/to/session")
        ```
    """

    def __init__(self, *, version_from: VersionSource | None = None, default: type[TDataset] | None = None) -> None:
        self._entries: list[tuple[str, SpecifierSet, type[TDataset]]] = []
        self._version_from = version_from
        self.default = default

    @property
    def entries(self) -> tuple[tuple[str, type[TDataset]], ...]:
        """The registered ``(specifier, class)`` pairs, as given and in registration order."""
        return tuple((text, dataset) for text, _, dataset in self._entries)

    def register(self, specifier: str, dataset: type[TDataset]) -> type[TDataset]:
        """Register a dataset class for a version range.

        Args:
            specifier: A ``packaging`` version specifier, such as ``">=0.4,<0.5"``.
            dataset: The dataset class for that range.

        Returns:
            The dataset class.

        Raises:
            ValueError: If ``specifier`` is not a valid specifier.
            TypeError: If ``dataset`` is not a ``Dataset`` subclass.
        """
        try:
            spec = SpecifierSet(specifier)
        except InvalidSpecifier as exc:
            raise ValueError(f"'{specifier}' is not a valid version specifier: {exc}") from exc
        if not (isinstance(dataset, type) and issubclass(dataset, Dataset)):
            raise TypeError(f"Expected a Dataset subclass, got {dataset!r}.")
        self._entries.append((specifier, spec, dataset))
        return dataset

    def resolve(self, version: str) -> type[TDataset]:
        """Return the class registered for a version.

        Args:
            version: The version; pre-release and build suffixes are ignored.

        Returns:
            The class of the first range that contains the version.

        Raises:
            UnsupportedVersionError: If the version is not a version or no range contains it.
        """
        release = release_version(version)
        for _, spec, dataset in self._entries:
            if spec.contains(release, prereleases=True):
                return dataset
        ranges = ", ".join(f"'{text}'" for text, _, _ in self._entries) or "none"
        raise UnsupportedVersionError(f"No contract is registered for version '{version}' (registered: {ranges}).")

    def infer_version(self, root: str | os.PathLike[str]) -> str | None:
        """Read the version of the dataset at ``root``.

        Args:
            root: The root folder of the session.

        Returns:
            The version, or None when it cannot be found.
        """
        path = _as_path(root)
        if self._version_from is not None:
            return self._version_from(path)
        candidates = [dataset for _, _, dataset in self._entries]
        if self.default is not None:
            candidates.append(self.default)
        tried: set[type[TDataset]] = set()
        for dataset in candidates:
            if dataset in tried:
                continue
            tried.add(dataset)
            version = _metadata_version(dataset, path)
            if version is not None:
                return version
        return None

    def open(self, root: str | os.PathLike[str], version: str | None = None) -> TDataset:
        """Open the dataset at ``root`` with the class for its version.

        Args:
            root: The root folder of the session.
            version: The version to use; None to infer it with ``infer_version``.

        Returns:
            An instance of the matching class, rooted at ``root``.

        Raises:
            UnsupportedVersionError: If no class matches the version, or the version cannot be
                found and there is no ``default``.
        """
        if version is None:
            version = self.infer_version(root)
            if version is None:
                if self.default is None:
                    raise UnsupportedVersionError(
                        f"Could not find the version of the dataset at '{root}'; pass version= "
                        "or give ContractVersions a default= class."
                    )
                return self.default(root)
        return self.resolve(version)(root)
