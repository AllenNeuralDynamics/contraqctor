"""Core of class-declared contracts: ``DataStream``, ``Reader``, ``Paths`` and ``optional``.

A ``DataStream`` knows where it lives (``path``, relative to its parent), how to read itself
(``_read``) and caches what it read. ``Reader`` is the base of every stream that reads: the
annotated class attributes of a ``Reader`` subclass are its settings, and the class is turned
into a dataclass automatically, so a stream needs neither an ``__init__`` nor a decorator.
"""

import abc
import contextvars
import dataclasses
import logging
import os
import pathlib
import typing
from contextlib import contextmanager
from typing import IO, Any, Callable, ClassVar, Generic, Iterator, Protocol, TypeAlias, cast, runtime_checkable

from typing_extensions import Self, TypeVar, dataclass_transform

from contraqctor._typing import ErrorOnLoad, TData, UnsetData, is_unset

if typing.TYPE_CHECKING:
    import rich.tree

logger = logging.getLogger("contraqctor.contract")

_SEPARATOR = "::"
_PATH_API = ("__truediv__", "exists", "open")

_implicit_loading = contextvars.ContextVar("implicit_loading", default=True)


@contextmanager
def implicit_loading(value: bool = True) -> Iterator[None]:
    """Control whether accessing ``.data`` loads a stream that has not been loaded yet.

    Args:
        value: True to load on access (the default behaviour), False to require an explicit ``load()``.

    Yields:
        None. The setting applies inside the ``with`` block.

    Examples:
        ```python
        with implicit_loading(False):
            stream.data  # raises ValueError unless stream.load() was called
        ```
    """
    token = _implicit_loading.set(value)
    try:
        yield
    finally:
        _implicit_loading.reset(token)


@contextmanager
def local_file(path: os.PathLike[str]) -> Iterator[pathlib.Path]:
    """Provide a real local file for a library that cannot read from a path object.

    This is the single place where a stream's path object is turned into a local file. Today
    every path is local, so the path is yielded as a ``pathlib.Path``.

    Args:
        path: The path object of the file, usually a stream's ``resolved_path``.

    Yields:
        A local ``pathlib.Path`` for the file.
    """
    yield pathlib.Path(os.fspath(path))


class Paths:
    """Candidate locations for one stream, tried in order.

    The first candidate is the primary path; the others are fallbacks, used when the primary
    does not exist (for example, a file that was renamed between acquisitions).

    Args:
        primary: The preferred location.
        *fallbacks: Locations tried, in order, when the primary does not exist.

    Examples:
        ```python
        manipulator = HarpDevice(Paths("HarpManipulator.harp", "StepperDriver.harp"))
        ```
    """

    def __init__(self, primary: str | os.PathLike[str], /, *fallbacks: str | os.PathLike[str]) -> None:
        candidates = (primary, *fallbacks)
        for candidate in candidates:
            if isinstance(candidate, (Paths, tuple, list)):
                raise TypeError("Paths(...) candidates must be single paths, not Paths, tuples or lists.")
        self._candidates: tuple[str | os.PathLike[str], ...] = candidates

    @property
    def candidates(self) -> tuple[str | os.PathLike[str], ...]:
        """All candidates, primary first."""
        return self._candidates

    def __iter__(self) -> Iterator[str | os.PathLike[str]]:
        return iter(self._candidates)

    def __len__(self) -> int:
        return len(self._candidates)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Paths) and self._candidates == other._candidates

    def __hash__(self) -> int:
        return hash(self._candidates)

    def __repr__(self) -> str:
        return f"Paths({', '.join(repr(c) for c in self._candidates)})"


PathInput: TypeAlias = str | os.PathLike[str] | Paths
"""What a stream accepts as ``path``: one path, or several candidates wrapped in ``Paths``."""


@runtime_checkable
class StreamPath(Protocol):
    """The path API a stream's ``resolved_path`` provides and readers may use.

    ``pathlib.Path`` satisfies it structurally; so can a remote path object (for example an
    fsspec-backed ``UPath``). Readers use these methods instead of ``str(...)``, ``Path(...)``
    or the builtin ``open(...)``.
    """

    def __fspath__(self) -> str:
        """Return the file system representation of the path."""
        ...

    def __truediv__(self, key: str | os.PathLike[str], /) -> "StreamPath":
        """Join the path with ``key``."""
        ...

    def exists(self) -> bool:
        """Whether the path exists."""
        ...

    def is_file(self) -> bool:
        """Whether the path is a file."""
        ...

    def is_dir(self) -> bool:
        """Whether the path is a directory."""
        ...

    def open(
        self,
        mode: Any = ...,
        buffering: int = ...,
        encoding: str | None = ...,
        errors: str | None = ...,
        newline: str | None = ...,
    ) -> IO[Any]:
        """Open the file the path points to."""
        ...

    def read_text(self, encoding: str | None = ..., errors: str | None = ...) -> str:
        """Read the file as text."""
        ...

    def read_bytes(self) -> bytes:
        """Read the file as bytes."""
        ...

    def glob(self, pattern: str) -> Iterator["StreamPath"]:
        """Iterate over the paths under this one that match ``pattern``."""
        ...

    def match(self, pattern: str, /) -> bool:
        """Whether the path matches the glob-style ``pattern`` (from the right)."""
        ...

    def stat(self) -> os.stat_result:
        """Return the file status."""
        ...

    def relative_to(self, other: str | os.PathLike[str], /) -> "StreamPath":
        """Return the path relative to ``other``."""
        ...

    @property
    def name(self) -> str:
        """The final path component."""
        ...

    @property
    def stem(self) -> str:
        """The final path component without its suffix."""
        ...

    @property
    def suffix(self) -> str:
        """The file extension of the final component."""
        ...

    @property
    def parent(self) -> "StreamPath":
        """The logical parent of the path."""
        ...


class AbsentStreamError(FileNotFoundError):
    """Raised by ``.data`` on an optional stream that was loaded and found absent."""


class AmbiguousPathError(OSError):
    """Raised when a declared path matches several entries of a folder that differ only in case."""


def _as_path(value: Any) -> StreamPath:
    """Convert one path to a path object.

    A ``str`` or a plain ``os.PathLike`` becomes a ``pathlib.Path``; an object that already has
    the pathlib API (``/``, ``exists``, ``open``) is kept as is, so remote path objects survive.

    Args:
        value: The path to convert.

    Returns:
        A path object.

    Raises:
        TypeError: If ``value`` is not a path.
    """
    if isinstance(value, str):
        return pathlib.Path(value)
    if all(hasattr(value, attr) for attr in _PATH_API):
        return value
    if isinstance(value, os.PathLike):
        return pathlib.Path(value)
    raise TypeError(f"Expected a str, os.PathLike or Paths(...) as path, got {type(value).__name__}.")


def _path_candidates_from(value: Any) -> tuple[StreamPath, ...]:
    """Convert a ``path`` argument to its candidate path objects.

    Args:
        value: ``None``, a single path, or ``Paths``.

    Returns:
        The candidates, primary first; empty for ``None``.

    Raises:
        TypeError: If ``value`` is a tuple or list (use ``Paths(...)``) or not a path.
    """
    if value is None:
        return ()
    if isinstance(value, Paths):
        return tuple(_as_path(candidate) for candidate in value.candidates)
    if isinstance(value, (tuple, list)):
        raise TypeError("A stream path cannot be a tuple or list; use Paths(primary, *fallbacks) for candidates.")
    return (_as_path(value),)


def _parts(path: Any) -> tuple[str, ...]:
    """Return the components of a relative path object.

    Args:
        path: A path object.

    Returns:
        Its ``parts`` when it has them, else the parts of its ``os.fspath`` form.
    """
    parts = getattr(path, "parts", None)
    if isinstance(parts, tuple):
        return cast(tuple[str, ...], parts)
    return pathlib.PurePath(os.fspath(path)).parts


def _is_absolute(path: Any) -> bool:
    """Whether a path object is absolute.

    Args:
        path: A path object.

    Returns:
        The result of its ``is_absolute()`` when it has one, else of its ``os.fspath`` form.
    """
    is_absolute = getattr(path, "is_absolute", None)
    if callable(is_absolute):
        return bool(is_absolute())
    return pathlib.PurePath(os.fspath(path)).is_absolute()


def _list_folder(folder: StreamPath) -> list[str]:
    """List the entry names of a folder.

    Args:
        folder: The folder.

    Returns:
        The names of its entries; empty when it does not exist or cannot be listed.
    """
    iterdir = getattr(folder, "iterdir", None)
    try:
        entries = iterdir() if callable(iterdir) else folder.glob("*")
        return [entry.name for entry in entries]
    except (OSError, NotImplementedError):
        return []


FolderListings: TypeAlias = dict[str, list[str]]
"""Entry names of the folders listed during one resolution, keyed by ``str(folder)``."""


def resolve_path(
    base: StreamPath,
    relative: StreamPath,
    *,
    listings: FolderListings | None = None,
    list_folder: Callable[[StreamPath], list[str]] = _list_folder,
) -> StreamPath:
    """Join ``relative`` to ``base``, matching components case-insensitively when needed.

    The exact path is used when it exists. Otherwise each component of ``relative`` is looked
    up in the listing of the folder above it: an entry with the exact name is used as is, else
    the single entry whose name differs only in case. With no match the exact path is returned
    (and reported as missing by the caller). Each folder is listed at most once per
    ``listings`` dictionary, so a resolution over several candidates can share one.

    A case-insensitive match logs a warning naming the declared and the actual path, once per
    pair in a process (a stream resolves its path on every access).

    Args:
        base: The folder ``relative`` is relative to.
        relative: The declared relative path.
        listings: Folder listings already made in this resolution; filled in place.
        list_folder: Lists the entry names of a folder (replaceable in tests).

    Returns:
        The resolved path; ``base / relative`` when it exists or when nothing matches.

    Raises:
        AmbiguousPathError: If a component matches several entries that differ only in case.

    Examples:
        ```python
        resolve_path(Path("session/behavior"), Path("Logs/EndSession.json"))
        # -> session/behavior/Logs/endsession.json on a case-sensitive file system
        ```
    """
    exact = base / relative
    if exact.exists() or _is_absolute(relative):
        return exact
    listings = {} if listings is None else listings
    current = base
    drifted = False
    for part in _parts(relative):
        if part in ("", ".", ".."):
            current = current / part
            continue
        key = str(current)
        names = listings.get(key)
        if names is None:
            names = listings[key] = list_folder(current)
        if part in names:
            current = current / part
            continue
        folded = part.casefold()
        matches = sorted(name for name in names if name.casefold() == folded)
        if not matches:
            return exact
        if len(matches) > 1:
            raise AmbiguousPathError(
                f"Path '{exact}' matches several entries of '{current}' that differ only in case: {matches}"
            )
        current = current / matches[0]
        drifted = True
    if drifted:
        _warn_case_drift(exact, current)
    return current


_CASE_WARNINGS: set[tuple[str, str]] = set()
"""``(declared, actual)`` pairs already warned about by ``resolve_path``."""


def _warn_case_drift(declared: StreamPath, actual: StreamPath) -> None:
    """Warn, once per pair, that a declared path was found under a different case.

    Args:
        declared: The path as declared.
        actual: The path found case-insensitively.
    """
    key = (str(declared), str(actual))
    if key in _CASE_WARNINGS:
        return
    _CASE_WARNINGS.add(key)
    logger.warning("Path '%s' does not exist; using case-insensitive match '%s'.", declared, actual)


def _stem(path: os.PathLike[str]) -> str:
    """Return the stem of a path object.

    Args:
        path: A path object.

    Returns:
        The final component of the path without its suffix.
    """
    stem = getattr(path, "stem", None)
    if isinstance(stem, str):
        return stem
    return pathlib.PurePath(os.fspath(path)).stem


_STATE_DEFAULTS: dict[str, Any] = {
    "_parent": None,
    "_default_name": None,
    "_optional": False,
    "_optional_children": False,
    "_name": None,
    "_description": None,
    "_path_candidates": (),
    "path": None,
}
"""Per-instance state other than the cache, with initial values (set in ``DataStream.__new__``)."""

_CACHE_ATTRIBUTES = ("_data", "_absent", "_chosen_path")
"""Per-instance cache attributes, reset by ``DataStream._reset_cache``."""

_STATE_ATTRIBUTES = frozenset({*_STATE_DEFAULTS, *_CACHE_ATTRIBUTES})
"""Names of every per-instance attribute ``DataStream`` creates."""


class DataStream(abc.ABC, Generic[TData]):
    """Abstract base of every node in a contract: a stream that has a location and data.

    A stream's ``path`` is relative to its parent's ``resolved_path``; a stream with no path
    shares its parent's location. Data is read by ``_read``, cached by ``load`` and served by
    ``data`` (loading lazily under ``implicit_loading``).

    Args:
        path: Location of the stream relative to its parent, or ``Paths`` for candidates.
        name: Explicit name. Defaults to the attribute name given by the owning collection,
            else the stem of ``path``, else the class name.
        description: Optional human-readable description.

    Raises:
        ValueError: If ``name`` contains ``::``.
        TypeError: If ``path`` is a tuple or list.
    """

    _is_collection: ClassVar[bool] = False
    _name_from_path: ClassVar[bool] = True
    _TRANSIENT: ClassVar[tuple[str, ...]] = (*_CACHE_ATTRIBUTES, "_parent")

    path: os.PathLike[str] | None

    # Per-instance state, created in ``__new__`` (declarations only; DataStream is not a dataclass).
    _data: Any
    _absent: bool
    _chosen_path: StreamPath | None
    _parent: "DataStream[Any] | None"
    _default_name: str | None
    _optional: bool
    _optional_children: bool
    _name: str | None
    _description: str | None
    _path_candidates: tuple[StreamPath, ...]

    def __new__(cls, *args: Any, **kwargs: Any) -> Self:
        """Create the instance and its per-instance state.

        State lives here rather than in ``__init__`` so that it exists before a generated
        ``__init__`` assigns fields, survives subclasses that override ``__post_init__`` and is
        fresh after ``copy`` or ``pickle``.

        Args:
            *args: Ignored; consumed by ``__init__``.
            **kwargs: Ignored; consumed by ``__init__``.

        Returns:
            The new instance.
        """
        self = super().__new__(cls)
        self._init_state()
        return self

    def _init_state(self) -> None:
        """Create every per-instance attribute with its initial value."""
        for attr, value in _STATE_DEFAULTS.items():
            object.__setattr__(self, attr, value)
        self._reset_cache()

    def _reset_cache(self) -> None:
        """Forget cached data, error, absence and the chosen ``Paths`` candidate."""
        set_ = object.__setattr__
        set_(self, "_data", UnsetData)
        set_(self, "_absent", False)
        set_(self, "_chosen_path", None)

    def _has_cache(self) -> bool:
        """Whether the stream holds data, an error, absence or a chosen candidate.

        Returns:
            True if ``_reset_cache`` would change anything.
        """
        return (not is_unset(self._data)) or self._absent or self._chosen_path is not None

    def __init__(
        self, path: PathInput | None = None, *, name: str | None = None, description: str | None = None
    ) -> None:
        self.path = cast(Any, path)
        self.name = name
        self.description = description

    def __setattr__(self, name: str, value: Any) -> None:
        """Set an attribute, converting ``path`` to path objects on every assignment.

        Args:
            name: Attribute name.
            value: Attribute value.
        """
        if name == "path":
            candidates = _path_candidates_from(value)
            object.__setattr__(self, "_path_candidates", candidates)
            object.__setattr__(self, "_chosen_path", None)
            value = candidates[0] if candidates else None
        super().__setattr__(name, value)

    def __getstate__(self) -> dict[str, Any]:
        """Return the state copied by ``copy`` and ``pickle``: everything but cache and parent.

        Returns:
            The instance dictionary without transient state.
        """
        state = dict(self.__dict__)
        for key in self._TRANSIENT:
            state.pop(key, None)
        return state

    # identity

    @property
    def name(self) -> str:
        """Name of the stream.

        The explicit ``name``; else the name given by the owning collection; else the stem of
        ``path`` (not for collections); else the class name.
        """
        if self._name is not None:
            return self._name
        if self._default_name is not None:
            return self._default_name
        if self._name_from_path and self.path is not None:
            return _stem(self.path)
        return type(self).__name__

    @name.setter
    def name(self, value: str | None) -> None:
        """Set the explicit name; None falls back to the default name.

        Args:
            value: The new name, or None.

        Raises:
            ValueError: If ``value`` contains ``::``.
        """
        if value is not None and _SEPARATOR in value:
            raise ValueError(f"Stream name {value!r} cannot contain {_SEPARATOR!r}.")
        object.__setattr__(self, "_name", value)

    @property
    def description(self) -> str | None:
        """Description of the stream, or None."""
        if self._description is not None:
            return self._description
        return self._default_description()

    @description.setter
    def description(self, value: str | None) -> None:
        """Set the explicit description; None falls back to the default description.

        Args:
            value: The new description, or None.
        """
        object.__setattr__(self, "_description", value)

    def _default_description(self) -> str | None:
        """Description used when none was given.

        Returns:
            None for plain streams.
        """
        return None

    @property
    def parent(self) -> "DataStream[Any] | None":
        """The collection this stream belongs to, or None for a root."""
        return self._parent

    @property
    def resolved_name(self) -> str:
        """Names of all ancestors and this stream, joined with ``::``."""
        names = [self.name]
        node = self._parent
        while node is not None:
            names.append(node.name)
            node = node._parent
        return _SEPARATOR.join(reversed(names))

    @property
    def is_collection(self) -> bool:
        """Whether this stream holds other streams."""
        return self._is_collection

    @property
    def optional(self) -> bool:
        """Whether the stream is optional.

        True when it was tagged with ``optional(...)``, or when an ancestor was tagged with
        ``optional(..., include_children=True)``.
        """
        if self._optional:
            return True
        node = self._parent
        while node is not None:
            if node._optional_children:
                return True
            node = node._parent
        return False

    @property
    def optional_children(self) -> bool:
        """Whether the stream was tagged with ``optional(..., include_children=True)``.

        Every descendant of such a stream is optional, including children created at load time.
        """
        return self._optional_children

    # location

    @property
    def path_candidates(self) -> tuple[os.PathLike[str], ...]:
        """All declared candidate paths, primary first; empty when the stream has no path."""
        return self._path_candidates

    def _join(self, candidate: StreamPath, listings: FolderListings | None = None) -> StreamPath:
        """Join a candidate with the parent's resolved path, matching case-insensitively on a miss.

        Args:
            candidate: One of the stream's own candidates.
            listings: Folder listings shared by the candidates of one resolution.

        Returns:
            The candidate under the parent's ``resolved_path`` (see ``resolve_path``), or the
            candidate itself without parent.

        Raises:
            AmbiguousPathError: If the candidate matches several entries that differ only in case.
        """
        if self._parent is None:
            return candidate
        return resolve_path(self._parent.resolved_path, candidate, listings=listings)

    @property
    def resolved_path(self) -> StreamPath:
        """Location of the stream: the parent's ``resolved_path`` joined with this stream's path.

        With ``Paths``, the first candidate that exists, decided on first access and cached until
        ``clear()`` or ``load()``; the primary when none exists.

        Raises:
            ValueError: If neither the stream nor any ancestor has a path.
        """
        candidates = self._path_candidates
        if not candidates:
            if self._parent is None:
                raise ValueError(f"Stream '{self.resolved_name}' has no path and no parent to take one from.")
            return self._parent.resolved_path
        if len(candidates) == 1:
            return self._join(candidates[0])
        chosen = self._chosen_path
        if chosen is None:
            chosen = self._choose_candidate()
            object.__setattr__(self, "_chosen_path", chosen)
        return chosen

    def _choose_candidate(self) -> StreamPath:
        """Pick the first existing candidate, warning when a fallback is used.

        Returns:
            The first candidate that exists, or the primary when none does.

        Raises:
            AmbiguousPathError: If a candidate tried matches several entries that differ only in case.
        """
        listings: FolderListings = {}
        primary: StreamPath | None = None
        for candidate in self._path_candidates:
            path = self._join(candidate, listings)
            if primary is None:
                primary = path
            if path.exists():
                if path is not primary:
                    logger.warning(
                        "Stream '%s': primary path '%s' does not exist; using fallback '%s'.",
                        self.resolved_name,
                        primary,
                        path,
                    )
                return path
        return cast(StreamPath, primary)

    def exists(self) -> bool:
        """Whether any candidate path exists.

        Candidates are matched case-insensitively on a miss (see ``resolve_path``); a candidate
        matching several entries counts as existing, and its load reports the ambiguity.

        Returns:
            True if any candidate exists, or if the stream has no path of its own.
        """
        if not self._path_candidates:
            return True
        listings: FolderListings = {}
        for candidate in self._path_candidates:
            try:
                if self._join(candidate, listings).exists():
                    return True
            except AmbiguousPathError:
                return True
        return False

    # loading

    @abc.abstractmethod
    def _read(self) -> TData:
        """Read the stream's data from ``self.resolved_path``.

        Returns:
            The data.
        """

    def read(self) -> TData:
        """Read the data without caching it.

        Returns:
            The data.

        Raises:
            Exception: Whatever ``_read`` raises.
        """
        return self._read()

    def load(self) -> Self:
        """Read the data and cache it, or cache the error or the absence.

        An optional stream (see ``optional``) that does not exist is recorded as absent without
        reading. A ``Paths`` choice is re-decided before reading.

        Returns:
            The stream, for chaining.
        """
        self._reset_cache()
        try:
            if self.optional and not self.exists():
                object.__setattr__(self, "_absent", True)
                return self
            data: Any = self.read()
        except Exception as exc:  # pylint: disable=broad-except
            data = ErrorOnLoad(cast(Any, self), exception=self._explain_error(exc))
        object.__setattr__(self, "_data", data)
        return self

    def _explain_error(self, exc: Exception) -> Exception:
        """Replace a missing-file error of a multi-candidate stream with one listing every candidate.

        Args:
            exc: The exception raised by ``_read``.

        Returns:
            The exception to record.
        """
        if not isinstance(exc, FileNotFoundError) or len(self._path_candidates) < 2:
            return exc
        try:
            tried = [str(self._join(candidate)) for candidate in self._path_candidates]
        except (ValueError, OSError):
            tried = [str(candidate) for candidate in self._path_candidates]
        error = FileNotFoundError(f"Stream '{self.resolved_name}': none of the candidate paths could be read: {tried}")
        error.__cause__ = exc
        return error

    def clear(self) -> Self:
        """Forget cached data, error, absence and the chosen ``Paths`` candidate.

        Returns:
            The stream, for chaining.
        """
        self._reset_cache()
        return self

    @property
    def has_data(self) -> bool:
        """Whether data was loaded successfully."""
        return not (is_unset(self._data) or self.has_error)

    @property
    def has_error(self) -> bool:
        """Whether the last load failed."""
        return isinstance(self._data, ErrorOnLoad)

    @property
    def is_absent(self) -> bool:
        """Whether the stream is optional, was loaded and does not exist."""
        return self._absent

    @property
    def data(self) -> TData:
        """The loaded data, loaded on first access under ``implicit_loading``.

        Raises:
            AbsentStreamError: If the stream is optional and absent.
            ValueError: If the data is not loaded and implicit loading is disabled.
            Exception: The error recorded by the last load.
        """
        return self._solve_data_load()

    def _solve_data_load(self) -> TData:
        """Return the cached data, loading it implicitly when allowed.

        A cached error or absence is not retried here; ``load()`` retries explicitly.

        Returns:
            The data.
        """
        if self.has_data:
            return cast(TData, self._data)
        if not (self.has_error or self._absent) and _implicit_loading.get():
            self.load()
        if self.has_error:
            cast(ErrorOnLoad, self._data).raise_from_error()
        if self._absent:
            raise AbsentStreamError(f"Optional stream '{self.resolved_name}' is absent.")
        if not self.has_data:
            raise ValueError("Data has not been loaded yet.")
        return cast(TData, self._data)

    def collect_errors(self) -> list[ErrorOnLoad]:
        """Collect the load errors of this stream and its descendants.

        Absent optional streams are not errors.

        Returns:
            The errors, depth first.
        """
        if self.has_error:
            return [cast(ErrorOnLoad, self._data)]
        errors: list[ErrorOnLoad] = []
        for stream in self:
            errors.extend(stream.collect_errors())
        return errors

    def load_all(self, strict: bool = False) -> Self:
        """Load this stream, unless it already has data, and then all its descendants.

        Args:
            strict: If True, raise the first load error instead of recording it.

        Returns:
            The stream, for chaining.

        Raises:
            Exception: The first load error, when ``strict`` is True.
        """
        if not self.has_data:
            self.load()
        if self.has_error:
            if strict:
                cast(ErrorOnLoad, self._data).raise_from_error()
            return self
        for stream in self:
            stream.load_all(strict=strict)
        return self

    # traversal

    def __iter__(self) -> Iterator["DataStream[Any]"]:
        """Iterate over child streams; a leaf has none.

        Returns:
            An iterator over the children.
        """
        return iter(())

    def walk(self) -> Iterator["DataStream[Any]"]:
        """Iterate over all descendants, depth first.

        Yields:
            Each descendant stream.
        """
        for child in self:
            yield child
            yield from child.walk()

    # hooks

    def _settings(self) -> dict[str, Any]:
        """The stream's settings.

        Returns:
            An empty dict; ``Reader`` returns its fields.
        """
        return {}

    def _describe_details(self) -> dict[str, Any]:
        """Extra details for ``describe()``; must never trigger a load.

        Returns:
            An empty dict by default.
        """
        return {}

    def _data_type(self) -> type | None:
        """The type of the data, from the ``DataStream[...]`` base parameter when concrete.

        Returns:
            The data type (the origin for a parameterized generic), or None if not concrete.
        """
        for klass in type(self).__mro__:
            for base in klass.__dict__.get("__orig_bases__", ()):
                origin = typing.get_origin(base)
                if origin not in (DataStream, Reader):
                    continue
                args = typing.get_args(base)
                if not args or isinstance(args[0], typing.TypeVar):
                    continue
                data_type = typing.get_origin(args[0]) or args[0]
                return data_type if isinstance(data_type, type) else None
        return None

    # description and rendering

    def describe(self, *, check_presence: bool = True, sizes: bool = False) -> dict[str, Any]:
        """Describe the stream and its descendants as a JSON-safe dictionary; never loads.

        Args:
            check_presence: Whether to report each stream's ``state`` (resolved path and status).
            sizes: Whether to report the size of each stream whose resolved path is a file.

        Returns:
            The description, as returned by ``describe_contract``.
        """
        from .utils import describe_contract

        return describe_contract(self, check_presence=check_presence, sizes=sizes)

    def __rich__(self) -> "rich.tree.Tree":
        """Render the stream as a ``rich`` tree (used by ``rich.print`` and the rich console).

        Returns:
            The tree.
        """
        from .render import to_rich

        return to_rich(self.describe())

    def _repr_html_(self) -> str:
        """Render the stream as an HTML tree (used by Jupyter).

        Returns:
            The HTML fragment.
        """
        from .render import to_html

        return to_html(self.describe())

    # tree

    def _clone(self) -> Self:
        """Copy the stream without data, absence, chosen candidate or parent.

        Returns:
            The copy.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement _clone().")

    def _set_parent(self, parent: "DataStream[Any]") -> None:
        """Attach the stream to its parent.

        Args:
            parent: The owning collection.
        """
        object.__setattr__(self, "_parent", parent)
        object.__setattr__(self, "_chosen_path", None)


TStream = TypeVar("TStream", bound=DataStream[Any])
"""Type variable for a stream type."""


def optional(stream: TStream, *, include_children: bool = False) -> TStream:
    """Tag a stream as optional.

    An optional stream that does not exist is recorded as absent when loaded, rather than as an
    error. The stream itself is returned, so the declared type is unchanged and never ``None``.

    With ``include_children=True`` every descendant is optional too: the declared children of a
    collection, and the children a dynamic collection creates when it loads (the registers of a
    ``HarpDevice``, the matches of a ``MapFromPaths``). Descendants inherit the setting through
    their parent, so it also applies to children created later and survives cloning.

    Args:
        stream: The stream to tag.
        include_children: Whether every descendant of the stream is optional as well.

    Returns:
        The same stream.

    Examples:
        ```python
        class Behavior(Collection):
            # A command folder only holds the registers that were written.
            harp_commands = optional(HarpDevice("HarpCommands/Behavior.harp"), include_children=True)
        ```
    """
    object.__setattr__(stream, "_optional", True)
    if include_children:
        object.__setattr__(stream, "_optional_children", True)
    return stream


@dataclasses.dataclass(kw_only=True, eq=False, repr=False)
class _StreamFields:
    """The fields every ``Reader`` shares; a separate base so type checkers see ``path`` as positional."""

    path: PathInput | None = dataclasses.field(default=None, kw_only=False)
    name: str | None = None
    description: str | None = None


# The dataclass leaves the defaults as class attributes; drop them so that the ``name`` and
# ``description`` properties of ``DataStream`` are found and ``path`` stays an instance attribute.
for _field_name in ("path", "name", "description"):
    delattr(_StreamFields, _field_name)
del _field_name

_IDENTITY_FIELDS = frozenset({"path", "name", "description"})
_UNCACHED_FIELDS = frozenset({"name", "description"})


@dataclass_transform(kw_only_default=True, field_specifiers=(dataclasses.field,))
class Reader(_StreamFields, DataStream[TData]):  # pyright: ignore[reportIncompatibleVariableOverride]
    """A stream that reads. Annotated class attributes of a subclass are its settings.

    Every subclass is turned into a dataclass when it is defined: its settings are
    keyword-only constructor arguments and public attributes. A mutable default needs
    ``dataclasses.field(default_factory=...)``; validation goes in ``__post_init__``.

    Examples:
        ```python
        class Upper(Reader[str]):
            suffix: str = "!"

            def _read(self) -> str:
                return self.resolved_path.read_text().upper() + self.suffix

        Upper("a.txt", suffix="?").data
        ```
    """

    if typing.TYPE_CHECKING:
        # For type checkers only: the constructor takes ``name`` / ``description`` from the
        # ``_StreamFields`` dataclass fields, but on an instance they are the ``DataStream``
        # properties (``name`` is always a ``str``). At runtime the properties are inherited.

        @property
        def name(self) -> str:  # pyright: ignore[reportIncompatibleVariableOverride]
            """Name of the stream."""
            ...

        @name.setter
        def name(self, value: str | None) -> None:  # pyright: ignore[reportIncompatibleVariableOverride]
            """Set the explicit name."""
            ...

        @property
        def description(self) -> str | None:  # pyright: ignore[reportIncompatibleVariableOverride]
            """Description of the stream, or None."""
            ...

        @description.setter
        def description(self, value: str | None) -> None:  # pyright: ignore[reportIncompatibleVariableOverride]
            """Set the explicit description."""
            ...

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Turn the subclass into a dataclass.

        Args:
            **kwargs: Forwarded to ``super().__init_subclass__``.
        """
        super().__init_subclass__(**kwargs)
        dataclasses.dataclass(cls, kw_only=True, eq=False, repr=False)

    def __setattr__(self, name: str, value: Any) -> None:
        """Set an attribute; changing a field other than ``name`` / ``description`` clears the cache.

        Args:
            name: Attribute name.
            value: Attribute value.
        """
        super().__setattr__(name, value)
        if name in _UNCACHED_FIELDS:
            return
        if name in getattr(type(self), "__dataclass_fields__", ()) and self._has_cache():
            self._reset_cache()

    def _settings(self) -> dict[str, Any]:
        """Every field except ``path``, ``name`` and ``description``.

        Returns:
            Field names mapped to their values.
        """
        return {f.name: getattr(self, f.name) for f in dataclasses.fields(self) if f.name not in _IDENTITY_FIELDS}

    def _clone(self) -> Self:
        """Copy the stream with its settings, candidates and optional tag, and fresh state.

        Returns:
            The copy.
        """
        changes: dict[str, Any] = {"name": self._name, "description": self._description}
        if len(self._path_candidates) > 1:
            changes["path"] = Paths(*self._path_candidates)
        clone = dataclasses.replace(self, **changes)
        object.__setattr__(clone, "_optional", self._optional)
        object.__setattr__(clone, "_optional_children", self._optional_children)
        return clone
