"""``ContractVersions``: pick the contract class of a dataset from its version.

A pipeline usually has one ``Dataset`` class per data format version. ``ContractVersions``
holds them by version range, reads the version of a session and opens it with the matching
class, so each pipeline does not reimplement "read the version, pick the class by range".
"""

import dataclasses
import itertools
import json
import logging
import os
import re
from typing import Any, Callable, Generic, Literal

from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import Version
from typing_extensions import TypeVar

from .base import AmbiguousPathError, StreamPath, _as_path
from .collection import Dataset
from .metadata import BaseMetadata

__all__ = [
    "ContractVersions",
    "PrereleasePolicy",
    "is_prerelease",
    "UnsupportedVersionError",
    "VersionRange",
    "VersionSource",
    "release_version",
]

TDataset = TypeVar("TDataset", bound=Dataset, default=Dataset)
"""Type variable for the dataset classes a ``ContractVersions`` holds."""

TDataset_co = TypeVar("TDataset_co", bound=Dataset, default=Dataset, covariant=True)
"""Covariant type variable for the dataset class of a ``VersionRange``."""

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


@dataclasses.dataclass(frozen=True)
class VersionRange(Generic[TDataset_co]):
    """A dataset class and the range of versions it reads.

    Args:
        spec: A ``packaging`` version specifier, such as ``">=0.4,<0.5"``.
        dataset: The dataset class for that range.
        best_effort: Why the class only fits this range on a best-effort basis;
            ``ContractVersions.open`` warns with it and records it on the dataset. None for an
            exact fit.

    Raises:
        ValueError: If ``spec`` is not a valid specifier.
        TypeError: If ``dataset`` is not a ``Dataset`` subclass.

    Examples:
        ```python
        VersionRange(">=0.4,<0.5", V04Dataset)
        VersionRange("<0.4", V04Dataset, best_effort="no dedicated contract")
        ```
    """

    spec: str
    dataset: type[TDataset_co]
    best_effort: str | None = None
    specifier: SpecifierSet = dataclasses.field(init=False, repr=False, compare=False)
    """The parsed ``spec``."""

    def __post_init__(self) -> None:
        try:
            specifier = SpecifierSet(self.spec)
        except InvalidSpecifier as exc:
            raise ValueError(f"'{self.spec}' is not a valid version specifier: {exc}") from exc
        if not (isinstance(self.dataset, type) and issubclass(self.dataset, Dataset)):
            raise TypeError(f"Expected a Dataset subclass, got {self.dataset!r}.")
        object.__setattr__(self, "specifier", specifier)

    def contains(self, version: Version) -> bool:
        """Whether the range contains a (release) version.

        Args:
            version: The version.

        Returns:
            True if the specifier admits it.
        """
        return self.specifier.contains(version, prereleases=True)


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


_ABOVE = (0, 0, 0, 1)
_BELOW = 999_999


def _probe_versions(ranges: "tuple[VersionRange[Any], ...]") -> list[Version]:
    """Versions at and around every boundary of the ranges, to test them for overlap.

    For each version in a specifier (``>=0.6`` gives ``0.6``) the probes are the version itself,
    one just above (``0.6.0.0.0.1``) and one just below (``0.5.999999``); the upper bound implied by
    ``~=`` and ``==X.*`` is added as a boundary, and ``0`` is always probed.

    Args:
        ranges: The ranges.

    Returns:
        The probe versions, sorted and unique.
    """
    boundaries: set[Version] = set()
    for version_range in ranges:
        for specifier in version_range.specifier:
            text = specifier.version
            wildcard = text.endswith(".*")
            try:
                boundary = release_version(text.rstrip(".*"))
            except UnsupportedVersionError:
                continue
            boundaries.add(boundary)
            release = boundary.release
            if wildcard:
                boundaries.add(Version(".".join(map(str, (*release[:-1], release[-1] + 1)))))
            if specifier.operator == "~=" and len(release) >= 2:
                boundaries.add(Version(".".join(map(str, (*release[:-2], release[-2] + 1)))))
    probes: set[Version] = {Version("0")}
    for boundary in boundaries:
        release = boundary.release
        probes.add(boundary)
        probes.add(Version(".".join(map(str, (*release, *_ABOVE)))))
        nonzero = [index for index, part in enumerate(release) if part > 0]
        if nonzero:
            last = nonzero[-1]
            below = (*release[:last], release[last] - 1, _BELOW, _BELOW)
            probes.add(Version(".".join(map(str, below))))
    return sorted(probes)


def _check_overlaps(ranges: "tuple[VersionRange[Any], ...]") -> None:
    """Raise if two ranges contain a common version.

    Overlap is tested on probe versions (see ``_probe_versions``): every boundary of every range,
    one version just above and one just below it, and ``0``. Two ranges built from ``<``, ``<=``,
    ``>``, ``>=``, ``==``, ``~=`` and ``==X.*`` that overlap always share one of these probes,
    because their intersection starts at ``0`` or at one of their boundaries. The check can miss
    an overlap narrower than the probe step (one that holds only versions between ``X`` and
    ``X.0.0.0.1``), and ignores ``===`` arbitrary versions.

    Args:
        ranges: The ranges.

    Raises:
        ValueError: If two ranges overlap.
    """
    probes = _probe_versions(ranges)
    for first, second in itertools.combinations(ranges, 2):
        common = next((probe for probe in probes if first.contains(probe) and second.contains(probe)), None)
        if common is not None:
            raise ValueError(
                f"Version ranges '{first.spec}' ({_class_name(first.dataset)}) and '{second.spec}' "
                f"({_class_name(second.dataset)}) overlap: both contain {common}."
            )


def _task_file_candidates(datasets: list[type[Dataset]], root: StreamPath) -> list[tuple[StreamPath, str]]:
    """The task file locations the metadata of some dataset classes declare, under ``root``.

    The primary path of every class comes first, then every first fallback, and so on; within
    one rank the locations are sorted by path, so the order of ``datasets`` does not matter.
    Each location is listed once, at its first (lowest) rank. Classes without metadata add
    nothing.

    Args:
        datasets: The dataset classes.
        root: The root folder of the session.

    Returns:
        ``(path, encoding)`` pairs.
    """
    per_class: list[list[tuple[StreamPath, str]]] = []
    for dataset in datasets:
        attr = next((a for a, child in dataset._declared.items() if isinstance(child, BaseMetadata)), None)
        if attr is None:
            continue
        metadata: BaseMetadata = getattr(dataset(root), attr)
        stream = metadata.task
        paths: list[tuple[StreamPath, str]] = []
        for candidate in stream.path_candidates:
            try:
                paths.append((stream._join(_as_path(candidate)), stream.encoding))
            except AmbiguousPathError:
                continue
        per_class.append(paths)
    ordered: list[tuple[StreamPath, str]] = []
    seen: set[str] = set()
    for rank in itertools.zip_longest(*per_class):
        for item in sorted((item for item in rank if item is not None), key=lambda item: str(item[0])):
            if str(item[0]) not in seen:
                seen.add(str(item[0]))
                ordered.append(item)
    return ordered


def _file_version(path: StreamPath, encoding: str) -> str | None:
    """Read ``version`` (else ``schema_version``) from a JSON file.

    Args:
        path: The file.
        encoding: Its encoding.

    Returns:
        The version, or None when the file is missing, unreadable or has none.
    """
    try:
        if not path.exists():
            return None
        with path.open("r", encoding=encoding) as file:
            content: Any = json.load(file)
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

    A registry is built once, from its ``VersionRange``s; the type checker infers ``TDataset``
    as the union of their classes, so ``open`` returns ``A | B``. Ranges are ``packaging``
    specifiers (``">=0.4,<0.5"``) and must not overlap (``ValueError`` at construction; see
    ``_check_overlaps`` for how it is tested), so the order they are given in does not matter.
    Pre-release and build suffixes are ignored when matching (``"1.0.0-rc.1"`` matches
    ``">=1.0.0"``).

    The version of a session is read by ``version_from``. The default reads the task file
    declared by the metadata of the registered classes (and ``default``): every class's primary
    location first, then their fallbacks, sorted by path within each rank and each location
    once; the first file found that has a ``version`` (else ``schema_version``) gives it, so the
    order of the ranges does not matter. When the files found carry different versions, a
    warning names them and the one used. The session file is not used.

    When no version can be found, ``open`` uses ``default`` if one was given, else the latest
    contract (``latest``: the range with the highest lower bound), and logs a warning naming
    the class. An explicit ``version`` always wins.

    A range with ``best_effort=`` is a contract known not to fit those versions exactly;
    ``open`` logs a warning with the version, class and message, and records the message on
    the dataset (``Dataset.best_effort``, ``describe()["best_effort"]``).

    Args:
        *ranges: The version ranges and their classes.
        prerelease: What to do with a pre-release version (``"1.0.0-rc.1"``) in ``resolve``
            and ``open``: ``"accept"`` it, ``"warn"`` (log a warning), or ``"error"`` (raise
            ``UnsupportedVersionError``). Matching always ignores the suffix.
        default: The class used when no version can be found; None to use ``latest``.
        version_from: Reads the version of the dataset at a root folder; None to use the
            task file of the registered classes' metadata.

    Raises:
        ValueError: If two ranges overlap or ``prerelease`` is not a policy.
        TypeError: If a range is not a ``VersionRange``.

    Examples:
        ```python
        versions = ContractVersions(
            VersionRange(">=1,<2", V1Dataset),
            VersionRange(">=0.4,<0.5", V04Dataset),
            VersionRange("<0.4", V04Dataset, best_effort="no dedicated contract"),
            prerelease="warn",
        )
        versions.resolve("1.0.0-rc.2")   # V1Dataset, with a warning
        ds = versions.open("path/to/session")   # V1Dataset | V04Dataset
        ```
    """

    def __init__(
        self,
        *ranges: VersionRange[TDataset],
        prerelease: PrereleasePolicy = "accept",
        default: type[TDataset] | None = None,
        version_from: VersionSource | None = None,
    ) -> None:
        if prerelease not in ("accept", "warn", "error"):
            raise ValueError(f"prerelease must be 'accept', 'warn' or 'error', got {prerelease!r}.")
        for version_range in ranges:
            if not isinstance(version_range, VersionRange):
                raise TypeError(f"Expected a VersionRange, got {version_range!r}.")
        _check_overlaps(ranges)
        self._ranges: tuple[VersionRange[TDataset], ...] = ranges
        self._version_from = version_from
        self.default = default
        self.prerelease: PrereleasePolicy = prerelease

    @property
    def ranges(self) -> tuple[VersionRange[TDataset], ...]:
        """The version ranges, as given."""
        return self._ranges

    @property
    def latest(self) -> type[TDataset]:
        """The class whose range has the highest lower bound.

        A range without a lower bound (``"<0.4"``) ranks lowest; on a tie the first given wins.

        Raises:
            UnsupportedVersionError: If there are no ranges.
        """
        if not self._ranges:
            raise UnsupportedVersionError("No contract is registered.")
        best, best_bound = self._ranges[0], _lower_bound(self._ranges[0].specifier)
        for version_range in self._ranges[1:]:
            bound = _lower_bound(version_range.specifier)
            if bound is not None and (best_bound is None or bound > best_bound):
                best, best_bound = version_range, bound
        return best.dataset

    def resolve(self, version: str) -> type[TDataset]:
        """Return the class for a version.

        Args:
            version: The version; pre-release and build suffixes are ignored when matching.

        Returns:
            The class of the range that contains the version.

        Raises:
            UnsupportedVersionError: If the version is not a version, no range contains it, or it
                is a pre-release and ``prerelease="error"``.
        """
        return self._match(version).dataset

    def _match(self, version: str) -> VersionRange[TDataset]:
        """Find the range of a version, applying the pre-release policy.

        Args:
            version: The version.

        Returns:
            The range that contains the version.

        Raises:
            UnsupportedVersionError: If the version is not a version, no range contains it, or it
                is a pre-release and ``prerelease="error"``.
        """
        release = release_version(version)
        if self.prerelease != "accept" and is_prerelease(version):
            if self.prerelease == "error":
                raise UnsupportedVersionError(f"Version '{version}' is a pre-release; pre-releases are not supported.")
            logger.warning("Version '%s' is a pre-release; matching it as %s.", version, release)
        for version_range in self._ranges:
            if version_range.contains(release):
                return version_range
        ranges = ", ".join(f"'{version_range.spec}'" for version_range in self._ranges) or "none"
        raise UnsupportedVersionError(f"No contract is registered for version '{version}' (registered: {ranges}).")

    def describe(self, version: str) -> dict[str, Any]:
        """Describe the contract for a version, without any session.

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
        datasets: list[type[Dataset]] = []
        for dataset in [version_range.dataset for version_range in self._ranges] + [self.default]:
            if dataset is not None and dataset not in datasets:
                datasets.append(dataset)
        found: list[tuple[StreamPath, str]] = []
        for candidate, encoding in _task_file_candidates(datasets, path):
            version = _file_version(candidate, encoding)
            if version is not None:
                found.append((candidate, version))
        if not found:
            return None
        used, version = found[0]
        if any(other != version for _, other in found[1:]):
            logger.warning(
                "Task files of the dataset at '%s' carry different versions (%s); using '%s' from '%s'.",
                root,
                ", ".join(f"'{file}': '{other}'" for file, other in found),
                version,
                used,
            )
        return version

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
                there are no ranges.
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
        version_range = self._match(version)
        opened = version_range.dataset(root)
        if version_range.best_effort is not None:
            logger.warning(
                "Version '%s' is opened with %s on a best-effort basis: %s",
                version,
                _class_name(version_range.dataset),
                version_range.best_effort,
            )
            object.__setattr__(opened, "_best_effort", version_range.best_effort)
        return opened


def _class_name(cls: type) -> str:
    """Return ``module.QualName`` of a class.

    Args:
        cls: The class.

    Returns:
        The qualified name.
    """
    return f"{cls.__module__}.{cls.__qualname__}"
