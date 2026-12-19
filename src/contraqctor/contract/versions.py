"""``ContractVersions``: pick the contract class of a dataset from its version.

A pipeline usually has one ``Dataset`` class per data format version. ``ContractVersions``
holds them by version range, reads the version of a session and opens it with the matching
class, so each pipeline does not reimplement "read the version, pick the class by range".
"""

import json
import logging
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
_LOWER_BOUND_OPERATORS = (">=", ">", "==", "~=", "===")

logger = logging.getLogger("contraqctor.contract")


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


def _lower_bound(spec: SpecifierSet) -> Version | None:
    """Return the lowest version a specifier set admits, as far as its bounds say.

    Args:
        spec: The specifier set.

    Returns:
        The highest of its ``>=``, ``>``, ``==``, ``~=`` and ``===`` versions, or None when it has
        no lower bound (for example ``"<0.4"``).
    """
    bounds: list[Version] = []
    for specifier in spec:
        if specifier.operator in _LOWER_BOUND_OPERATORS:
            try:
                bounds.append(release_version(specifier.version.rstrip(".*")))
            except UnsupportedVersionError:
                continue
    return max(bounds) if bounds else None


def _metadata_version(dataset: type[Dataset], root: StreamPath) -> str | None:
    """Read the version from the task file of a dataset class's ``Metadata``.

    The task file is read as raw JSON, through the path(s) the class declares; ``version`` is
    used, else ``schema_version`` (older task files). The session file is never used: its
    ``version`` is usually the version of the package that wrote it, not of the dataset.

    Args:
        dataset: A dataset class.
        root: The root folder of the session.

    Returns:
        The version, or None when the class declares no ``Metadata``, the task file is missing
        or unreadable, or it has no version.
    """
    attr = next((a for a, child in dataset._declared.items() if isinstance(child, Metadata)), None)
    if attr is None:
        return None
    metadata: Metadata[Any, Any, Any] = getattr(dataset(root), attr)
    stream = metadata["task"]
    try:
        if not stream.exists():
            return None
        with stream.resolved_path.open("r", encoding="utf-8") as file:
            content = json.load(file)
    except (OSError, ValueError):
        return None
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

    The version of a session is read by ``version_from``. The default reads the task file of
    the ``Metadata`` declared by the registered classes (and ``default``): its ``version``, else
    its ``schema_version``, through the path(s) each class declares. The session file is not
    used.

    When no version can be found, ``open`` uses ``default`` if one was given, else the latest
    registered contract (``latest``: the range with the highest lower bound), and logs a
    warning naming the class. An explicit ``version`` always wins.

    Args:
        version_from: Reads the version of the dataset at a root folder; None to use the
            task file of the registered classes' ``Metadata``.
        default: The class used when no version can be found; None to use ``latest``.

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

    @property
    def latest(self) -> type[TDataset]:
        """The registered class whose range has the highest lower bound.

        A range without a lower bound (``"<0.4"``) ranks lowest; on a tie the first registered
        wins.

        Raises:
            UnsupportedVersionError: If nothing is registered.
        """
        if not self._entries:
            raise UnsupportedVersionError("No contract is registered.")
        best_index, best_bound = 0, _lower_bound(self._entries[0][1])
        for index, (_, spec, _) in enumerate(self._entries[1:], start=1):
            bound = _lower_bound(spec)
            if bound is not None and (best_bound is None or bound > best_bound):
                best_index, best_bound = index, bound
        return self._entries[best_index][2]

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

        Without ``version`` the version is inferred with ``infer_version``. When none is found,
        ``default`` is used if given, else ``latest``, with a warning naming the class.

        Args:
            root: The root folder of the session.
            version: The version to use; None to infer it.

        Returns:
            An instance of the matching class, rooted at ``root``.

        Raises:
            UnsupportedVersionError: If no class matches the version, or no version is found and
                nothing is registered.
        """
        if version is None:
            version = self.infer_version(root)
            if version is None:
                dataset = self.default if self.default is not None else self.latest
                reason = "the default" if self.default is not None else "the latest registered contract"
                logger.warning(
                    "Could not find the version of the dataset at '%s'; using %s, %s.",
                    root,
                    reason,
                    f"{dataset.__module__}.{dataset.__qualname__}",
                )
                return dataset(root)
        return self.resolve(version)(root)
