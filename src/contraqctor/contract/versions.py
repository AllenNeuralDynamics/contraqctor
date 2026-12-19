"""``ContractVersions``: pick the contract class of a dataset from its version.

A pipeline usually has one ``Dataset`` class per data format version. ``ContractVersions``
holds them by version range, reads the version of a session and opens it with the matching
class, so each pipeline does not reimplement "read the version, pick the class by range".
"""

import logging
import os
import re
from typing import Any, Callable, Generic, Literal, NamedTuple

from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import Version
from typing_extensions import TypeVar

from .base import StreamPath, _as_path
from .collection import Dataset
from .metadata import BaseMetadata

__all__ = [
    "ContractVersions",
    "PrereleasePolicy",
    "is_prerelease",
    "UnsupportedVersionError",
    "VersionSource",
    "release_version",
]

TDataset = TypeVar("TDataset", bound=Dataset, default=Dataset)
"""Type variable for the dataset classes a ``ContractVersions`` holds."""

VersionSource = Callable[[StreamPath], str | None]
"""Reads the version of the dataset at a root folder; None when it cannot be found."""

PrereleasePolicy = Literal["accept", "warn", "error"]
"""What ``ContractVersions`` does with a pre-release version: accept it, warn, or raise."""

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


def is_prerelease(version: str) -> bool:
    """Whether a version has a pre-release suffix after its numeric release.

    A build suffix (``+...``) alone is not a pre-release.

    Args:
        version: A version string such as ``"1.0.0-rc.1"`` or ``"1.0.0+build.5"``.

    Returns:
        True for ``"1.0.0-rc.1"``, ``"1.0.0rc1"`` or ``"1.0.0-alpha+b"``; False for ``"1.0.0"`` or ``"1.0.0+b"``.

    Raises:
        UnsupportedVersionError: If the string does not start with a numeric release.
    """
    match = _RELEASE.match(version)
    if match is None:
        raise UnsupportedVersionError(f"'{version}' is not a version.")
    rest = version[match.end() :].strip()
    return bool(rest) and not rest.startswith("+")


class _Entry(NamedTuple):
    """One registered range."""

    text: str
    spec: SpecifierSet
    dataset: type[Any]
    best_effort: str | None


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
    """Read the version from the task file of a dataset class's metadata.

    The task file's ``.json`` (the raw object, independent of model validation) is read through
    the path(s) the class declares, so ``Metadata`` and ``JsonMetadata`` both work; ``version``
    is used, else ``schema_version`` (older task files). The session file is never used: its
    ``version`` is usually the version of the package that wrote it, not of the dataset.

    Args:
        dataset: A dataset class.
        root: The root folder of the session.

    Returns:
        The version, or None when the class declares no metadata, the task file is missing
        or unreadable, or it has no version.
    """
    attr = next((a for a, child in dataset._declared.items() if isinstance(child, BaseMetadata)), None)
    if attr is None:
        return None
    metadata: BaseMetadata = getattr(dataset(root), attr)
    stream = metadata.task
    try:
        if not stream.exists():
            return None
        content: Any = stream.json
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
    the metadata declared by the registered classes (and ``default``): its ``version``, else
    its ``schema_version``, through the path(s) each class declares. The session file is not
    used.

    When no version can be found, ``open`` uses ``default`` if one was given, else the latest
    registered contract (``latest``: the range with the highest lower bound), and logs a
    warning naming the class. An explicit ``version`` always wins.

    A range registered with ``best_effort=`` is a contract known not to fit those versions
    exactly; ``open`` logs a warning with the version, class and message, and records the
    message on the dataset (``Dataset.best_effort``, ``describe()["best_effort"]``).

    Args:
        version_from: Reads the version of the dataset at a root folder; None to use the
            task file of the registered classes' metadata.
        default: The class used when no version can be found; None to use ``latest``.
        prerelease: What to do with a pre-release version (``"1.0.0-rc.1"``) in ``resolve``
            and ``open``: ``"accept"`` it, ``"warn"`` (log a warning), or ``"error"`` (raise
            ``UnsupportedVersionError``). Matching always ignores the suffix.

    Examples:
        ```python
        versions = ContractVersions(prerelease="warn")
        versions.register(">=1.0.0", V1Dataset)
        versions.register(">=0.4,<0.5", V04Dataset)
        versions.register("<0.4", V04Dataset, best_effort="no dedicated contract")

        versions.resolve("1.0.0-rc.2")   # V1Dataset, with a warning
        ds = versions.open("path/to/session")
        ```
    """

    def __init__(
        self,
        *,
        version_from: VersionSource | None = None,
        default: type[TDataset] | None = None,
        prerelease: PrereleasePolicy = "accept",
    ) -> None:
        if prerelease not in ("accept", "warn", "error"):
            raise ValueError(f"prerelease must be 'accept', 'warn' or 'error', got {prerelease!r}.")
        self._entries: list[_Entry] = []
        self._version_from = version_from
        self.default = default
        self.prerelease: PrereleasePolicy = prerelease

    @property
    def entries(self) -> tuple[tuple[str, type[TDataset]], ...]:
        """The registered ``(specifier, class)`` pairs, as given and in registration order."""
        return tuple((entry.text, entry.dataset) for entry in self._entries)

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
        best_index, best_bound = 0, _lower_bound(self._entries[0].spec)
        for index, entry in enumerate(self._entries[1:], start=1):
            bound = _lower_bound(entry.spec)
            if bound is not None and (best_bound is None or bound > best_bound):
                best_index, best_bound = index, bound
        return self._entries[best_index].dataset

    def register(self, specifier: str, dataset: type[TDataset], *, best_effort: str | None = None) -> type[TDataset]:
        """Register a dataset class for a version range.

        Args:
            specifier: A ``packaging`` version specifier, such as ``">=0.4,<0.5"``.
            dataset: The dataset class for that range.
            best_effort: Why the class only fits this range on a best-effort basis; ``open``
                warns with it and records it on the dataset. None for an exact fit.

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
        self._entries.append(_Entry(specifier, spec, dataset, best_effort))
        return dataset

    def resolve(self, version: str) -> type[TDataset]:
        """Return the class registered for a version.

        Args:
            version: The version; pre-release and build suffixes are ignored when matching.

        Returns:
            The class of the first range that contains the version.

        Raises:
            UnsupportedVersionError: If the version is not a version, no range contains it, or it
                is a pre-release and ``prerelease="error"``.
        """
        return self._match(version).dataset

    def _match(self, version: str) -> _Entry:
        """Find the entry of a version, applying the pre-release policy.

        Args:
            version: The version.

        Returns:
            The first entry whose range contains the version.

        Raises:
            UnsupportedVersionError: If the version is not a version, no range contains it, or it
                is a pre-release and ``prerelease="error"``.
        """
        release = release_version(version)
        if self.prerelease != "accept" and is_prerelease(version):
            if self.prerelease == "error":
                raise UnsupportedVersionError(f"Version '{version}' is a pre-release; pre-releases are not supported.")
            logger.warning("Version '%s' is a pre-release; matching it as %s.", version, release)
        for entry in self._entries:
            if entry.spec.contains(release, prereleases=True):
                return entry
        ranges = ", ".join(f"'{entry.text}'" for entry in self._entries) or "none"
        raise UnsupportedVersionError(f"No contract is registered for version '{version}' (registered: {ranges}).")

    def describe(self, version: str) -> dict[str, Any]:
        """Describe the contract registered for a version, without any session.

        Args:
            version: The version.

        Returns:
            ``describe_contract(cls, check_presence=False)`` of the resolved class.

        Raises:
            UnsupportedVersionError: As ``resolve``.
        """
        from .utils import describe_contract

        return describe_contract(self.resolve(version), check_presence=False)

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
        candidates = [entry.dataset for entry in self._entries]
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
        ``default`` is used if given, else ``latest``, with a warning naming the class. A version
        in a best-effort range logs a warning and sets ``best_effort`` on the dataset.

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
                reason = "the default contract" if self.default is not None else "the latest registered contract"
                logger.warning(
                    "Could not find the version of the dataset at '%s'; opening it with %s, %s (v%s).",
                    root,
                    reason,
                    _class_name(dataset),
                    dataset.version,
                )
                return dataset(root)
        entry = self._match(version)
        opened = entry.dataset(root)
        if entry.best_effort is not None:
            logger.warning(
                "Version '%s' is opened with %s on a best-effort basis: %s",
                version,
                _class_name(entry.dataset),
                entry.best_effort,
            )
            object.__setattr__(opened, "_best_effort", entry.best_effort)
        return opened


def _class_name(cls: type) -> str:
    """Return ``module.QualName`` of a class.

    Args:
        cls: The class.

    Returns:
        The qualified name.
    """
    return f"{cls.__module__}.{cls.__qualname__}"
